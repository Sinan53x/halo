"""Tests for comicloc.data (offline; real-data checks run against frozen JSONL in data/).

Run: ``uv run --no-project --python 3.12 --with pytest python -m pytest tests/test_data.py``
or   ``python3 -m unittest tests.test_data``.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from comicloc.data import PEPPERCARROT_ATTRIBUTION, SPLITS
from comicloc.data import contamination as cont
from comicloc.data import firecrawl_provenance as prov
from comicloc.data import hf_dataset as hf
from comicloc.data import peppercarrot as pc
from comicloc.data import synthetic_manhwa as syn
from comicloc.schema import Bubble, ComicScene

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PC_DIR = ROOT / "data" / "peppercarrot"

SVG_HEAD = (
    '<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
    'xmlns:sodipodi="http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd" width="2481" height="3503">'
)


def make_page(texts: dict[str, Any]) -> str:
    """Build an Inkscape-like page. ``texts`` maps element id -> spec dict."""
    parts = [SVG_HEAD, '<g inkscape:groupmode="layer" inkscape:label="txt">']
    for eid, spec in texts.items():
        if spec["tag"] == "flowRoot":
            paras = "".join(f"<flowPara>{ln}</flowPara>" for ln in spec["lines"])
            parts.append(
                f'<flowRoot id="{eid}" transform="{spec.get("transform", "")}" style="font-size:40px;line-height:125%">'
                f'<flowRegion><rect x="{spec["x"]}" y="{spec["y"]}" width="{spec["w"]}" height="{spec["h"]}"/></flowRegion>'
                f"{paras}</flowRoot>"
            )
        else:
            spans = "".join(f'<tspan sodipodi:role="line" x="{spec["x"]}" y="{spec["y"]}">{ln}</tspan>' for ln in spec["lines"])
            parts.append(
                f'<text id="{eid}" x="{spec["x"]}" y="{spec["y"]}" transform="{spec.get("transform", "")}" '
                f'style="font-size:{spec.get("fs", 40)}px;text-anchor:middle">{spans}</text>'
            )
    parts.append("</g>")
    parts.append('<g inkscape:groupmode="layer" inkscape:label="notes"><text id="note1" x="5" y="5"><tspan>translator note</tspan></text></g>')
    parts.append('<g inkscape:groupmode="layer" inkscape:label="hidden" style="display:none"><text id="hid" x="5" y="5"><tspan>hidden</tspan></text></g>')
    parts.append("</svg>")
    return "".join(parts)


EN_PAGE = make_page({
    "b1": {"tag": "flowRoot", "lines": ["Carrot, don't", "touch that!"], "x": 100, "y": 100, "w": 400, "h": 200},
    "b2": {"tag": "text", "lines": ["Yes, Master."], "x": 1200, "y": 900},
    "sfx1": {"tag": "text", "lines": ["BOOM"], "x": 600, "y": 2000, "transform": "matrix(2,-1.2,0.6,3,0,0)"},
    "cred": {"tag": "text", "lines": ["www.peppercarrot.com 05/2014"], "x": 1200, "y": 3400},
})
KR_PAGE = make_page({
    "b1": {"tag": "flowRoot", "lines": ["당근아, 그거", "만지지 마!"], "x": 100, "y": 100, "w": 400, "h": 200},
    # different id than English -> must align spatially
    "b2-renamed": {"tag": "text", "lines": ["네, 스승님."], "x": 1210, "y": 905},
    "sfx1": {"tag": "text", "lines": ["쾅"], "x": 600, "y": 2000, "transform": "matrix(2,-1.2,0.6,3,0,0)"},
    "cred": {"tag": "text", "lines": ["www.peppercarrot.com 05/2014"], "x": 1200, "y": 3400},
})
TRANSCRIPT = """# Transcript

## Pages

### P01

Name|Position|Concatenate|Text|Whitespace (Optional)
----|--------|-----------|----|---------------------
Pepper|1|False|Carrot, don't touch that!
Sound|2|False|BOOM
Shichimi|3|False|Yes, Master.
Credits|4|False|www.peppercarrot.com 05/2014
"""
NAMES = {"Pepper": "후추", "Carrot": "당근", "Shichimi": "칠미"}


def scene(sid: str, ep: str, split: str, texts: list[str], **kw: Any) -> ComicScene:
    return ComicScene(
        scene_id=sid, episode_id=ep, page_num=1, source_lang=kw.get("lang", "ko"), target_lang="en",
        source="peppercarrot", license="CC-BY-4.0", attribution=PEPPERCARROT_ATTRIBUTION, split=split,
        bubbles=[Bubble(id=f"b{i + 1:02d}", order=i + 1, text_src=t, char_budget=40, reference_en="x") for i, t in enumerate(texts)],
        extra={"svg_url": "https://www.peppercarrot.com/0_sources/x.svg"},
    )


# --------------------------------------------------------------------------- SVG geometry & parsing


class TestGeometry(unittest.TestCase):
    def test_parse_transform_composition(self) -> None:
        m = pc.parse_transform("translate(10,20) scale(2)")
        self.assertEqual(pc.apply(m, 1, 1), (12.0, 22.0))
        r = pc.parse_transform("rotate(90)")
        x, y = pc.apply(r, 1, 0)
        self.assertAlmostEqual(x, 0.0, places=9)
        self.assertAlmostEqual(y, 1.0, places=9)
        self.assertEqual(pc.parse_transform(None), pc.IDENTITY)

    def test_transform_box_and_distortion(self) -> None:
        box = pc.transform_box((2, 0, 0, 3, 5, 7), 0, 0, 10, 10)
        self.assertEqual(box, (5, 7, 20, 30))
        rot, skew, ratio = pc.distortion((1, 0, 0.5, 1, 0, 0))
        self.assertGreater(skew, 20)
        self.assertAlmostEqual(rot, 0.0)

    def test_iou(self) -> None:
        self.assertAlmostEqual(pc.box_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertEqual(pc.box_iou((0, 0, 10, 10), (20, 20, 5, 5)), 0.0)


class TestSvgParsing(unittest.TestCase):
    def test_extracts_visible_objects_and_skips_notes_hidden(self) -> None:
        (w, h), objs = pc.parse_svg_text_objects(EN_PAGE)
        self.assertEqual((w, h), (2481.0, 3503.0))
        ids = [o.elem_id for o in objs]
        self.assertEqual(ids, ["b1", "b2", "sfx1", "cred"])
        b1 = objs[0]
        self.assertEqual(b1.text, "Carrot, don't touch that!")
        self.assertEqual(b1.bbox, (100.0, 100.0, 400.0, 200.0))
        self.assertIsNotNone(b1.region_local)
        self.assertGreaterEqual(b1.geometric_capacity(), len(b1.text))
        self.assertFalse(b1.looks_like_sfx)
        self.assertTrue(objs[2].looks_like_sfx)

    def test_cjk_line_join_and_hyphen_repair(self) -> None:
        self.assertEqual(pc.join_lines(["最后一项", "配料"]), "最后一项配料")
        self.assertEqual(pc.join_lines(["당근아,", "그거"]), "당근아, 그거")
        self.assertEqual(pc.join_lines(["magni-", "ficent"]), "magni-ficent")

    def test_parse_po_and_transcript(self) -> None:
        po = 'msgid ""\nmsgstr ""\n"Language: x\\n"\n\nmsgid "Pepper"\nmsgstr "후추"\n\nmsgid "(Miss) Saffron"\nmsgstr "사프란 (씨)"\n\nmsgid "Sound"\nmsgstr "소리"\n'
        entries = pc.parse_po(po)
        self.assertEqual(entries["Pepper"], "후추")
        names = pc.name_glossary(entries)
        self.assertEqual(names, {"Pepper": "후추", "Saffron": "사프란"})
        rows = pc.parse_transcript(TRANSCRIPT)[1]
        self.assertEqual([r.name for r in rows], ["Pepper", "Sound", "Shichimi", "Credits"])
        self.assertEqual(pc.text_key("Carrot,  don't…"), pc.text_key("carrot,don't..."))


class TestLinguistics(unittest.TestCase):
    def test_korean_honorifics(self) -> None:
        cases = {
            "사부님, 제자가 돌아왔습니다.": "hapsyo",
            "잠시만요! 예의는 갖춥시다!": "hapsyo",
            "선배, 저 먼저 가도 돼요?": "haeyo",
            "당근아… 버튼 눌러줘. 우리 친구니까…": "banmal",  # 니까 = "because", not hapsyo
            "우와!": "neutral",
        }
        for text, level in cases.items():
            self.assertEqual(pc.korean_honorific(text), level, text)
        self.assertIsNone(pc.korean_honorific("Hello"))

    def test_char_budget_always_fits_reference(self) -> None:
        for ref in ["Hi!", "Carrot, don't touch that!", "x" * 120]:
            for geom in (None, 1, 10, 10_000):
                b = pc.compute_char_budget(ref, geom)
                self.assertGreaterEqual(b, len(ref))
                self.assertLessEqual(b, math.ceil(len(ref) * 1.5) + 4 if geom else math.ceil(len(ref) * 1.1) + 2)
        self.assertEqual(pc.compute_char_budget("BOOM", None, is_sfx=True), 6)
        self.assertGreaterEqual(pc.compute_char_budget(None, 50), 8)


class TestPageScene(unittest.TestCase):
    def setUp(self) -> None:
        self.ep = pc.EpisodeInfo(folder="ep99_Test", number=99, total_pages=1, languages=["en", "kr"])
        self.scene, self.stats = pc.build_page_scene(
            episode=self.ep, page=1, lang="kr", src_svg=KR_PAGE.encode(), en_svg=EN_PAGE.encode(),
            transcript_rows=pc.parse_transcript(TRANSCRIPT)[1], names=NAMES, episode_title="Test",
            translators=["Tester"],
        )

    def test_alignment_by_id_then_spatial(self) -> None:
        self.assertEqual(self.stats.aligned_by_id, 3)
        self.assertEqual(self.stats.aligned_spatial, 1)
        self.assertEqual(self.stats.unaligned, 0)

    def test_scene_content(self) -> None:
        s = self.scene
        assert s is not None
        self.assertEqual(s.scene_id, "pc_ep99_p01_kr")
        self.assertEqual(s.source_lang, "ko")
        self.assertEqual(s.license, "CC-BY-4.0")
        self.assertEqual(s.attribution, PEPPERCARROT_ATTRIBUTION)
        self.assertEqual([b.text_src for b in s.bubbles], ["당근아, 그거 만지지 마!", "네, 스승님."])
        self.assertEqual([b.reference_en for b in s.bubbles], ["Carrot, don't touch that!", "Yes, Master."])
        self.assertEqual([b.speaker for b in s.bubbles], ["pepper", "shichimi"])
        self.assertEqual(s.bubbles[0].honorific_level, "banmal")
        self.assertEqual([x.text_src for x in s.sfx], ["쾅"])
        self.assertEqual(s.sfx[0].reference_en, "BOOM")
        self.assertNotIn("www", json.dumps(s.to_prompt_payload(), ensure_ascii=False))  # credits dropped
        self.assertEqual(s.glossary_seed.get("당근"), "Carrot")
        self.assertEqual({c.id: c.name_src for c in s.characters}, {"pepper": "후추", "shichimi": "칠미"})
        self.assertTrue(s.extra["gfx_url"].endswith("gfx_Pepper-and-Carrot_by-David-Revoy_E99P01.png"))
        for b in s.bubbles:
            self.assertGreaterEqual(b.char_budget, len(b.reference_en or ""))
        pc.validate_scene(s)

    def test_support_page_dropped(self) -> None:
        en = make_page({"x": {"tag": "text", "lines": ["Thanks to 1058 patrons!"], "x": 100, "y": 100}})
        kr = make_page({"x": {"tag": "text", "lines": ["후원자분께 감사드립니다!"], "x": 100, "y": 100}})
        sc, _ = pc.build_page_scene(episode=self.ep, page=2, lang="kr", src_svg=kr.encode(), en_svg=en.encode(),
                                    transcript_rows=[], names={}, episode_title="T")
        self.assertIsNone(sc)


# --------------------------------------------------------------------------- splitting


class TestSplitting(unittest.TestCase):
    def setUp(self) -> None:
        self.eps = {f"pc_ep{i:02d}": ({"ko", "zh", "ja"} if i <= 30 else {"zh", "ja"}) for i in range(1, 40)}

    def test_holdout_counts_and_determinism(self) -> None:
        a = pc.assign_episode_splits(self.eps)
        self.assertEqual(a, pc.assign_episode_splits(dict(reversed(list(self.eps.items())))))
        ev = [e for e, s in a.items() if s == "eval"]
        self.assertEqual(sum(1 for e in ev if "ko" in self.eps[e]), 5)
        self.assertEqual(sum(1 for e in ev if "ko" not in self.eps[e]), 2)
        val = [e for e, s in a.items() if s == "val"]
        self.assertEqual(len(val), 3)
        self.assertTrue(all("ko" in self.eps[e] for e in val))

    def test_holdout_eligible_respected(self) -> None:
        eligible = {f"pc_ep{i:02d}" for i in range(10, 40)}
        a = pc.assign_episode_splits(self.eps, holdout_eligible=eligible)
        self.assertTrue(all(a[e] == "train" for e in self.eps if e not in eligible))

    def test_split_by_episode_zero_leakage(self) -> None:
        a = pc.assign_episode_splits(self.eps)
        scenes = [scene(f"{e}_p{p:02d}_{lang}", e, "train", ["안녕하세요 여러분"]) for e in self.eps for p in (1, 2) for lang in ("kr", "cn")]
        out = pc.split_by_episode(scenes, a)
        self.assertEqual(sum(len(v) for v in out.values()), len(scenes))
        owner: dict[str, str] = {}
        for split, rows in out.items():
            for s in rows:
                self.assertEqual(s.split, split)
                self.assertEqual(owner.setdefault(s.episode_id, split), split)

    def test_leak_detector_and_missing_assignment(self) -> None:
        with self.assertRaises(AssertionError):
            pc.assert_no_episode_leakage({"train": [scene("a_p01", "a", "train", ["x"])], "eval": [scene("a_p02", "a", "eval", ["y"])]})
        with self.assertRaises(KeyError):
            pc.split_by_episode([scene("z_p01", "z", "train", ["x"])], {})


# --------------------------------------------------------------------------- contamination & audit


class TestContamination(unittest.TestCase):
    def test_exact_near_and_clean(self) -> None:
        line = "오늘은 정말로 마법 경연 대회가 시작되는 날이야, 모두 준비됐지?"
        train = [scene("t1", "ep_a", "train", [line]), scene("t2", "ep_b", "train", ["완전히 다른 이야기를 하는 장면입니다 여러분"])]
        ev_exact = [scene("e1", "ep_c", "eval", [line.replace(" ", "  ") + "!!"])]  # normalisation -> exact
        ev_near = [scene("e2", "ep_d", "eval", [line.replace("정말로", "진짜로")])]
        ev_clean = [scene("e3", "ep_e", "eval", ["전혀 관련 없는 새로운 대사가 여기에 있습니다"])]
        r = cont.check_contamination({"train": train}, {"eval": ev_exact + ev_near + ev_clean}, level="scene", threshold=0.6)
        self.assertEqual([x["protected"] for x in r.exact], ["e1"])
        self.assertIn("e2", [x["protected"] for x in r.near])
        self.assertNotIn("e3", [x["protected"] for x in r.exact + r.near])
        clean = cont.check_contamination({"train": train}, {"eval": ev_clean}, level="bubble")
        self.assertTrue(clean.clean)

    def test_english_reference_overlap_is_audited_separately(self) -> None:
        shared = "This is the identical English reference lettering shared across language variants."
        train = scene("t_en", "ep_en_a", "train", ["훈련 원문은 완전히 다릅니다"])
        ev = scene("e_en", "ep_en_b", "eval", ["评估源文本完全不同"])
        train.bubbles[0].reference_en = shared
        ev.bubbles[0].reference_en = shared
        r = cont.check_contamination({"train": [train]}, {"eval": [ev]}, level="bubble")
        self.assertEqual(r.exact, [])
        self.assertEqual(len(r.english_exact), 1)
        self.assertFalse(r.clean)
        kept, removed = cont.filter_contaminated([train], {"eval": [ev]})
        self.assertEqual(removed, ["t_en"])
        self.assertEqual(kept, [])

    def test_short_strings_ignored_and_episode_leak(self) -> None:
        r = cont.check_contamination({"train": [scene("t", "ep1", "train", ["아!"])]}, {"eval": [scene("e", "ep2", "eval", ["아!"])]}, level="bubble")
        self.assertEqual(r.exact, [])
        leak = cont.check_contamination({"train": [scene("t", "ep1", "train", ["abc"])]}, {"eval": [scene("e", "ep1", "eval", ["def"])]})
        self.assertEqual(leak.episode_leaks, [{"episode_id": "ep1", "splits": ["eval", "train"]}])

    def test_filter_contaminated_removes_train_side(self) -> None:
        line = "이 문장은 평가 세트에도 그대로 들어 있는 아주 긴 대사입니다"
        kept, removed = cont.filter_contaminated([scene("t1", "a", "train", [line]), scene("t2", "b", "train", ["학습에만 있는 완전히 다른 긴 대사 문장"])],
                                                 {"eval": [scene("e1", "c", "eval", [line])]})
        self.assertEqual(removed, ["t1"])
        self.assertEqual([s.scene_id for s in kept], ["t2"])

    def test_minhash_similarity_tracks_jaccard(self) -> None:
        h = cont.MinHasher(num_perm=128)
        a, b = cont.char_ngrams("the quick brown fox jumps over the lazy dog"), cont.char_ngrams("the quick brown fox jumped over the lazy dog")
        sa, sb = h.signature(a), h.signature(b)
        est = sum(x == y for x, y in zip(sa, sb)) / len(sa)
        self.assertLess(abs(est - cont.jaccard(a, b)), 0.2)


class TestAudit(unittest.TestCase):
    def test_good_and_bad_rows(self) -> None:
        good = scene("pc_ep01_p01_kr", "pc_ep01", "train", ["안녕"]).to_dict()
        self.assertEqual(cont.audit_row(good), [])
        bad_attr = dict(good, attribution="someone")
        self.assertTrue(any("David Revoy" in e for e in cont.audit_row(bad_attr)))
        bad_lic = dict(good, license="CC-BY-SA-4.0")
        self.assertTrue(any("license" in e for e in cont.audit_row(bad_lic)))
        syn_row = dict(good, source="nebius_synthetic", license="Apache-2.0", attribution="synthetic")
        self.assertTrue(any("generator_model" in e for e in cont.audit_row(syn_row)))
        missing = {k: v for k, v in good.items() if k != "split"}
        self.assertTrue(any("missing field split" in e for e in cont.audit_row(missing)))
        over = json.loads(json.dumps(good))
        over["bubbles"][0]["reference_en"] = "x" * 100
        self.assertTrue(any("exceeds" in e for e in cont.audit_row(over)))

    def test_audit_rows_sampling_and_duplicates(self) -> None:
        rows = [scene(f"pc_ep01_p{i:02d}_kr", "pc_ep01", "train", ["안녕"]).to_dict() for i in range(150)]
        rep = cont.audit_rows(rows + [rows[0]], sample_size=100)
        self.assertEqual(rep.checked, 100)
        self.assertEqual(rep.duplicate_scene_ids, ["pc_ep01_p00_kr"])
        self.assertFalse(rep.ok)


# --------------------------------------------------------------------------- synthetic


class FakeClient:
    def __init__(self, replies: dict[str, str]) -> None:
        self.replies = replies
        self.calls: list[str] = []

    def chat(self, model: str, messages: list[dict[str, str]], *, temperature: float = 0.0, max_tokens: int = 0) -> str:
        self.calls.append(model)
        return self.replies[model]


class TestSynthetic(unittest.TestCase):
    def test_dry_run_deterministic_and_tagged(self) -> None:
        reqs = syn.plan_requests(6, seed=1)
        a, rep = syn.generate_episodes(reqs, syn.DryRunGenerator(), syn.HeuristicCritic(), dry_run=True)
        b, _ = syn.generate_episodes(syn.plan_requests(6, seed=1), syn.DryRunGenerator(), syn.HeuristicCritic(), dry_run=True)
        self.assertEqual([s.to_json() for s in a], [s.to_json() for s in b])
        self.assertEqual(rep.kept_scenes, len(a))
        self.assertGreater(len(a), 0)
        self.assertEqual({s.source_lang for s in a}, {"ko", "zh"})
        self.assertEqual({s.genre for s in a}, set(syn.GENRES))
        self.assertTrue(any(s.is_injection_test for s in a))
        by_ep: dict[str, set[str]] = {}
        for s in a:
            self.assertEqual((s.source, s.license), ("nebius_synthetic", "Apache-2.0"))
            self.assertEqual(s.generator_model, syn.DRY_RUN_MODEL)
            self.assertEqual(s.generation_prompt_version, syn.PROMPT_VERSION)
            self.assertTrue(s.extra["dry_run"])
            self.assertEqual(syn.schema_errors(s), [])
            self.assertEqual(cont.audit_row(s.to_dict()), [])
            by_ep.setdefault(s.episode_id, set()).add(s.split)
        self.assertTrue(all(len(v) == 1 for v in by_ep.values()))
        ko_levels = {b.honorific_level for s in a if s.source_lang == "ko" for b in s.bubbles}
        self.assertTrue({"banmal", "haeyo", "hapsyo"} & ko_levels)

    def test_write_splits_cli(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(syn.main(["--dry-run", "--episodes", "4", "--out", d]), 0)
            for split in SPLITS:
                self.assertTrue((Path(d) / f"{split}.jsonl").exists())

    def test_live_requires_key(self) -> None:
        import os
        saved = os.environ.pop("NEBIUS_API_KEY", None)
        try:
            with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(syn.main(["--episodes", "1", "--out", d]), 2)
        finally:
            if saved is not None:
                os.environ["NEBIUS_API_KEY"] = saved

    def test_budget_clamp_and_json_conversion(self) -> None:
        req = syn.EpisodeRequest(episode_id="syn_x", genre="murim", source_lang="ko")
        obj = {"characters": [{"id": "a", "name_src": "가", "name_en": "A"}],
               "pages": [{"page_num": 1, "bubbles": [{"speaker": "a", "text_src": "사부님, 왔습니다.", "reference_en": "Master, I'm back.",
                                                     "char_budget": 3, "honorific_level": "bogus"}],
                          "sfx": [{"text_src": "쾅", "reference_en": "BANG", "char_budget": 999}]}]}
        (s,) = syn.episode_json_to_scenes(obj, req, generator_model="m")
        self.assertEqual(s.bubbles[0].char_budget, len("Master, I'm back."))
        self.assertEqual(s.bubbles[0].honorific_level, "neutral")
        self.assertEqual(s.sfx[0].char_budget, len("BANG") + 6)

    def test_nebius_generator_and_openrouter_critic_with_fake_clients(self) -> None:
        req = syn.plan_requests(1)[0]
        gen_json = json.dumps(syn.DryRunGenerator().generate_json(req), ensure_ascii=False)
        gen = syn.NebiusGenerator(FakeClient({"gen-model": f"```json\n{gen_json}\n```"}), model="gen-model")
        good = json.dumps({"naturalness": 5, "honorific_accuracy": 4, "schema_validity": 5, "issues": []})
        bad = json.dumps({"naturalness": 1, "honorific_accuracy": 1, "schema_validity": 2, "issues": ["stilted"]})
        critic = syn.OpenRouterCritic(FakeClient({"m1": good, "m2": good}), models=["m1", "m2"])
        kept, rep = syn.generate_episodes([req], gen, critic, dry_run=False)
        self.assertEqual(len(kept), rep.generated_scenes)
        self.assertEqual(kept[0].generator_model, "gen-model")
        self.assertEqual(kept[0].extra["critic"]["mean"]["honorific_accuracy"], 4.0)
        harsh = syn.OpenRouterCritic(FakeClient({"m1": good, "m2": bad}), models=["m1", "m2"])
        kept2, rep2 = syn.generate_episodes([req], gen, harsh, dry_run=False)
        self.assertEqual(kept2, [])
        self.assertEqual(rep2.rejected[0]["reason"], "critic_or_schema")

    def test_openai_source_tagging_and_speaker_resolution(self) -> None:
        req = syn.EpisodeRequest(episode_id="syn_y", genre="murim", source_lang="ko")
        obj = {"characters": [{"id": "mujin", "name_src": "이무진", "name_en": "Lee Mujin"}],
               "pages": [{"page_num": 1,
                          "bubbles": [{"speaker": "Lee Mujin", "addressee": "이무진",
                                       "text_src": "사부님, 왔습니다.", "reference_en": "Master, I'm back.",
                                       "char_budget": 20, "honorific_level": "hapsyo"}],
                          "sfx": []}]}
        (s,) = syn.episode_json_to_scenes(obj, req, generator_model="gpt-4.1-mini",
                                          source=syn.OPENAI_SOURCE,
                                          attribution=syn.OPENAI_SYNTHETIC_ATTRIBUTION)
        self.assertEqual(s.source, "openai_synthetic")
        self.assertEqual(s.attribution, syn.OPENAI_SYNTHETIC_ATTRIBUTION)
        self.assertEqual((s.bubbles[0].speaker, s.bubbles[0].addressee), ("mujin", "mujin"))
        self.assertEqual(syn.schema_errors(s), [])

    def test_heuristic_critic_flags_mislabelled_banmal(self) -> None:
        s = ComicScene(scene_id="syn_a_p01_ko", episode_id="syn_a", page_num=1, source_lang="ko", target_lang="en",
                       source="nebius_synthetic", license="Apache-2.0", attribution="x", split="train",
                       bubbles=[Bubble(id=f"b{i}", order=i, text_src="선배님, 도와주세요.", char_budget=30, honorific_level="banmal",
                                       reference_en="Sunbae, help me.") for i in range(1, 3)],
                       generator_model="m", generation_prompt_version=syn.PROMPT_VERSION)
        self.assertFalse(syn.HeuristicCritic().review(s).passed)


# --------------------------------------------------------------------------- provenance & HF card


class TestProvenanceAndCard(unittest.TestCase):
    def test_license_first_collection(self) -> None:
        pages = {
            "https://a/readme": "Licensed under the Creative Commons Attribution 4.0 International license.",
            "https://a/nolicense": "just a page",
        }
        targets = [prov.Target("https://a/readme", "upstream", "CC-BY-4.0", ""), prov.Target("https://a/nolicense", "license", "CC-BY-4.0", ""),
                   prov.Target("https://a/never", "license", "CC-BY-4.0", "")]
        doc = prov.collect(targets, mode="direct", fetch=lambda u: pages[u], min_interval_s=0, max_pages=2, today="2026-12-02")
        self.assertEqual([r.status for r in doc.records], ["archived", "rejected_no_license"])
        self.assertIn("Attribution 4.0", doc.records[0].license_evidence or "")
        off = prov.collect(mode="offline")
        self.assertTrue(all(r.status == "static" for r in off.records))
        with tempfile.TemporaryDirectory() as d:
            path = prov.write(off, Path(d) / "p.json")
            self.assertIn("David Revoy", path.read_text(encoding="utf-8"))

    def test_render_card(self) -> None:
        rows = {"train": [scene("a_p01", "a", "train", ["안녕하세요"]).to_dict()], "val": [scene("b_p01", "b", "val", ["반가워"]).to_dict()],
                "eval": [scene("c_p01", "c", "eval", ["잘 가"], lang="zh").to_dict()]}
        contamination = {"scene_exact": 0, "scene_near": 0, "bubble_exact": 0, "bubble_near": 0,
                         "scene_english_exact": 0, "scene_english_near": 0, "bubble_english_exact": 0,
                         "bubble_english_near": 0, "episode_leaks": 0, "audit": "pass"}
        card = hf.render_card(hf.compute_stats(rows), credits={"ko": ["T"]}, synthetic_stats=hf.compute_stats(rows),
                              contamination=contamination)
        for needle in ("license:\n- cc-by-4.0\n- apache-2.0", "David Revoy", "https://creativecommons.org/licenses/by/4.0/",
                       "Changes made", "White Circle Halo Competition", "path: eval.jsonl", "config_name: synthetic",
                       "english-reference exact=0"):
            self.assertIn(needle, card)

    def test_push_to_hub_is_private_by_default_and_public_is_opt_in(self) -> None:
        calls = []

        class FakeApi:
            def __init__(self, token: str) -> None:
                self.token = token

            def create_repo(self, repo_id: str, repo_type: str, exist_ok: bool, private: bool) -> None:
                calls.append((repo_id, repo_type, exist_ok, private))

            def upload_folder(self, folder_path: str, repo_id: str, repo_type: str) -> None:
                calls.append(("upload", folder_path, repo_id, repo_type))

        import types
        old_token = os.environ.get("HF_TOKEN")
        old_module = sys.modules.get("huggingface_hub")
        os.environ["HF_TOKEN"] = "test-token"
        sys.modules["huggingface_hub"] = types.SimpleNamespace(HfApi=FakeApi)
        try:
            with tempfile.TemporaryDirectory() as d:
                hf.push_to_hub(d, "user/ds")
                hf.push_to_hub(d, "user/ds", private=False)
        finally:
            if old_token is None:
                os.environ.pop("HF_TOKEN", None)
            else:
                os.environ["HF_TOKEN"] = old_token
            if old_module is None:
                sys.modules.pop("huggingface_hub", None)
            else:
                sys.modules["huggingface_hub"] = old_module
        self.assertEqual(calls[0], ("user/ds", "dataset", True, True))
        self.assertEqual(calls[2], ("user/ds", "dataset", True, False))


# --------------------------------------------------------------------------- real frozen Pepper&Carrot output


@unittest.skipUnless((PC_DIR / "train.jsonl").exists(), "frozen Pepper&Carrot data not built")
class TestRealPepperCarrotData(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = cont.load_split_dir(PC_DIR)
        cls.scenes = {k: [ComicScene.from_dict(r) for r in v] for k, v in cls.raw.items()}
        cls.inventory = json.loads((PC_DIR / "inventory.json").read_text(encoding="utf-8"))

    def test_size_budget(self) -> None:
        total = sum(p.stat().st_size for p in PC_DIR.rglob("*") if p.is_file())
        self.assertLess(total, 5 * 1024 * 1024)

    def test_counts_match_inventory(self) -> None:
        t = self.inventory["totals"]
        self.assertEqual(sum(len(v) for v in self.raw.values()), t["scenes"])
        self.assertEqual(sum(len(r["bubbles"]) for v in self.raw.values() for r in v), t["bubbles"])
        self.assertEqual(sum(len(r["sfx"]) for v in self.raw.values() for r in v), t["sfx"])
        self.assertGreaterEqual(t["episodes_with_scenes"], 35)
        self.assertGreaterEqual(t["bubbles"], 3000)

    def test_every_row_audits_and_validates(self) -> None:
        rows = [r for v in self.raw.values() for r in v]
        rep = cont.audit_rows(rows, sample_size=len(rows))
        self.assertTrue(rep.ok, rep.errors[:5])
        for split, scenes in self.scenes.items():
            for s in scenes:
                self.assertEqual(s.split, split)
                self.assertEqual(s.source, "peppercarrot")
                self.assertIn(s.source_lang, ("ko", "zh", "ja"))
                pc.validate_scene(s)
                for b in s.bubbles:
                    self.assertTrue(pc._CJK_ANY.search(b.text_src), b.text_src)

    def test_whole_episode_split_zero_leakage(self) -> None:
        pc.assert_no_episode_leakage(self.scenes)
        langs_by_ep: dict[str, set[str]] = {}
        for s in (x for v in self.scenes.values() for x in v):
            langs_by_ep.setdefault(s.episode_id, set()).add(s.source_lang)
        ev = {s.episode_id for s in self.scenes["eval"]}
        self.assertEqual(sum(1 for e in ev if "ko" in langs_by_ep[e]), 5)
        self.assertEqual(sum(1 for e in ev if "ko" not in langs_by_ep[e]), 2)
        self.assertEqual(len({s.episode_id for s in self.scenes["val"]}), 3)
        for ep in self.inventory["episodes"]:
            in_rows = {s.split for v in self.scenes.values() for s in v if s.episode_id == ep["episode_id"]}
            self.assertLessEqual(in_rows, {ep["split"]})

    def test_no_contamination(self) -> None:
        prot = {k: v for k, v in self.scenes.items() if k != "train"}
        for level in ("scene", "bubble"):
            r = cont.check_contamination({"train": self.scenes["train"]}, prot, level=level)
            self.assertTrue(r.clean, (level, r.exact[:3], r.near[:3]))

    def test_korean_quality_signals(self) -> None:
        ko = [b for v in self.scenes.values() for s in v if s.source_lang == "ko" for b in s.bubbles]
        self.assertGreater(len(ko), 1000)
        levels = {b.honorific_level for b in ko}
        self.assertTrue({"banmal", "haeyo", "hapsyo"} <= levels)
        with_ref = sum(1 for b in ko if b.reference_en)
        self.assertGreater(with_ref / len(ko), 0.98)
        with_speaker = sum(1 for b in ko if b.speaker)
        self.assertGreater(with_speaker / len(ko), 0.6)


if __name__ == "__main__":
    unittest.main()
