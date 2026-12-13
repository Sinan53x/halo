"""Offline tests for the Round 3 frontier synthetic corpus engine (no network, no keys)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from comicloc.data import synthetic_r3 as r3
from comicloc.data.contamination import audit_rows
from comicloc.schema import Bubble, CharacterSpec, ComicScene

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "synthetic_manhwa_r3"

SRC = {
    "ko": {"line": "{n}, 별빛 검법을 써!", "short": "헉!", "sfx": "쾅", "name": "한별", "term": "별빛 검법",
           "term_en": "Starlight Blade", "name_en": "Hanbyeol", "reg": "banmal"},
    "zh": {"line": "{n}，快用星光剑法！", "short": "小心！", "sfx": "轰", "name": "林澈", "term": "星光剑法",
           "term_en": "Starlight Blade", "name_en": "Lin Che", "reg": "casual"},
    "ja": {"line": "{n}、星光剣法を使え！", "short": "うそっ！", "sfx": "ドン", "name": "ハルト", "term": "星光剣法",
           "term_en": "Starlight Blade", "name_en": "Haruto", "reg": "plain"},
}


_RANGES = {"ko": (0xAC00, 0xD7A3), "zh": (0x4E00, 0x9FA5), "ja": (0x3041, 0x3093)}


def noise(lang: str, *key: object, n: int = 8) -> str:
    import random

    rng = random.Random("|".join(map(str, key)))
    lo, hi = _RANGES[lang]
    return "".join(chr(rng.randint(lo, hi)) for _ in range(n))


def fake_episode(req: r3.R3Request, *, n_bubbles: int = 8, n_sfx: int = 3, variant: int = 0) -> dict:
    """A valid generator JSON episode; ``variant`` makes text unique per episode."""
    s = SRC[req.source_lang]
    pages = []
    for p in range(1, r3.N_PAGES + 1):
        bubbles = []
        for i in range(n_bubbles):
            if i % 3 == 0:
                bubbles.append({"speaker": "c2", "addressee": "c1", "kind": "shout", "honorific_level": s["reg"],
                                "text_src": s["short"], "reference_en": "No way!"})
            else:
                tag = f"{variant}{p}{i}"
                bubbles.append({"speaker": "c1", "addressee": "c2", "kind": "dialogue", "honorific_level": s["reg"],
                                "text_src": s["line"].format(n=s["name"]) + noise(req.source_lang, variant, p, i),
                                "reference_en": f"{s['name_en']}, use the {s['term_en']}! ({tag})"})
        sfx = [{"text_src": s["sfx"], "reference_en": "thud!"} for _ in range(n_sfx)]
        pages.append({"page_num": p, "panel_summary": f"page {p}", "bubbles": bubbles, "sfx": sfx})
    return {
        "episode_title": "Test", "logline": "test",
        "characters": [
            {"id": "c1", "name_src": s["name"], "name_en": s["name_en"], "speech_style": "brash",
             "honorific_level": s["reg"]},
            {"id": "c2", "name_src": "X" + s["name"], "name_en": "Other", "speech_style": "calm",
             "honorific_level": r3.REGISTERS[req.source_lang][1]},
        ],
        "glossary_seed": {s["term"]: s["term_en"], s["name"]: s["name_en"], "아": "Ah", "적": "Enemy"},
        "pages": pages,
    }


def req_for(lang: str, i: int = 0) -> r3.R3Request:
    return next(r for r in r3.plan_requests(i + 1, langs=(lang,)) if r.index == i)


# --------------------------------------------------------------------------- planning & prompts


def test_plan_is_deterministic_balanced_and_namespaced():
    reqs = r3.plan_requests(12)
    assert reqs == r3.plan_requests(12)
    assert len(reqs) == 36 and len({r.episode_id for r in reqs}) == 36
    for lang in r3.LANGS:
        mine = [r for r in reqs if r.source_lang == lang]
        assert {r.genre for r in mine} == set(r3.GENRE_KEYS)
        assert all(f"_{lang}_r3_" in r.episode_id and len(set(r.relations)) == 2 for r in mine)


def test_generation_prompt_carries_plan_registers_and_sfx_rules():
    req = req_for("ja", 3)
    msgs = r3.build_generation_messages(req)
    text = msgs[1]["content"]
    assert "plain | polite | keigo" in text and "ALL-CAPS" in text and "PAGE PLAN" in text
    plan = r3.page_plan(req)
    assert len(plan) == r3.N_PAGES
    for slots, n_sfx in plan:
        assert 8 <= len(slots) <= 12 and slots.count("S") >= 2 and slots.count("L") >= 2
        assert r3.SFX_PER_PAGE[0] <= n_sfx <= r3.SFX_PER_PAGE[1]
    assert r3.page_plan(req) != r3.page_plan(req.retry())


# --------------------------------------------------------------------------- conversion & gates


@pytest.mark.parametrize("lang", r3.LANGS)
def test_conversion_matches_comicscene_schema_and_passes_gate(lang):
    req = req_for(lang)
    conv = r3.episode_to_scenes(fake_episode(req), req)
    assert conv.issues == []
    assert len(conv.scenes) == r3.N_PAGES
    for s in conv.scenes:
        assert ComicScene.from_dict(json.loads(s.to_json())).to_dict() == s.to_dict()
        assert s.source == "openai_synthetic" and s.license == "Apache-2.0"
        assert s.generator_model == "gpt-4.1" and s.generation_prompt_version == "r3-frontier-v1"
        assert s.scene_id.startswith(s.episode_id) and s.split == "train"
        assert all(b.honorific_level in (*r3.REGISTERS[lang], "neutral") for b in s.bubbles)
        assert all(len(u.reference_en) <= u.char_budget for u in [*s.bubbles, *s.sfx])
        assert all(x.reference_en == "THUD!" for x in s.sfx)
        tight = [b for b in s.bubbles if len(b.reference_en) / b.char_budget >= 0.85]
        assert len(tight) >= 2
    assert audit_rows([s.to_dict() for s in conv.scenes]).ok


def test_glossary_hygiene_drops_particles_unused_and_protected_terms():
    texts = ["별빛 검법을 써!", "한별아, 달빛 성채로 가자"]
    raw = {"별빛 검법": "Starlight Blade", "아": "Ah", "적": "Enemy", "무지개 탑": "Rainbow Tower",
           "달빛 성채": "Moonlit Citadel", "한별": "한별"}
    gloss, dropped = r3.clean_glossary(raw, "ko", texts, protected_terms={"달빛성채"})
    assert gloss == {"별빛 검법": "Starlight Blade"}
    reasons = dict(d.split(":") for d in dropped)
    assert reasons["아"] == reasons["적"] == "too_short"
    assert reasons["무지개 탑"] == "unused" and reasons["달빛 성채"] == "protected_eval_term"
    assert reasons["한별"] == "bad_english"


def test_gate_rejects_sparse_pages_missing_sfx_and_inconsistent_terms():
    req = req_for("ko")
    assert any("bubble_count" in i for i in r3.episode_to_scenes(fake_episode(req, n_bubbles=4), req).issues)
    assert any("sfx_count" in i for i in r3.episode_to_scenes(fake_episode(req, n_sfx=1), req).issues)
    ep = fake_episode(req)
    for page in ep["pages"]:
        for b in page["bubbles"]:
            b["reference_en"] = b["reference_en"].replace("Starlight Blade", "star sword")
    assert any(i.startswith("term_consistency") for i in r3.episode_to_scenes(ep, req).issues)


def test_gate_rejects_protected_eval_character_names():
    req = req_for("zh")
    ep = fake_episode(req)
    ep["characters"][1]["name_en"] = "Pepper"
    issues = r3.episode_to_scenes(ep, req, protected_terms={"pepper"}).issues
    assert any(i.startswith("protected_eval_name") for i in issues)


def test_japanese_gate_requires_kana():
    req = req_for("ja")
    ep = fake_episode(req)
    for page in ep["pages"]:
        for b in page["bubbles"]:
            b["text_src"] = "星光剣法"
    assert any(i.startswith("ja_kana_ratio") for i in r3.episode_to_scenes(ep, req).issues)


def test_budget_policy_is_deterministic_and_pepper_carrot_like():
    refs = [f"line number {i} with some words" for i in range(400)]
    ratios = [len(t) / r3.bubble_budget(t, f"k{i}") for i, t in enumerate(refs)]
    assert all(0.5 < x < 1.0 for x in ratios)
    assert 0.7 <= sorted(ratios)[len(ratios) // 2] <= 0.88
    assert r3.bubble_budget("Hi!", "k", force_tight=True) >= 4
    assert len("Long tight line!") / r3.bubble_budget("Long tight line!", "z", force_tight=True) >= 0.85


# --------------------------------------------------------------------------- critics


def critic_json(score: float, fatal: bool = False) -> str:
    return json.dumps({"scores": {c: score for c in r3.CRITERIA}, "fatal": fatal, "fatal_reasons": [],
                       "issues": []})


def test_parse_critic_clamps_and_flags_missing():
    v = r3.parse_critic("m", '```json\n{"scores": {' + ", ".join(f'"{c}": 9' for c in r3.CRITERIA) + "}}\n```")
    assert v.ok and v.mean == 5.0
    bad = r3.parse_critic("m", '{"scores": {"source_naturalness": 4}}')
    assert not bad.ok and bad.error.startswith("missing_scores")
    assert r3.parse_critic("m", "not json").error.startswith("parse")


def test_ensemble_pass_rule_mean_floor_and_fatal_majority():
    def ens(*items):
        return r3.EnsembleVerdict("e", [r3.parse_critic(f"m{i}", t) for i, t in enumerate(items)])

    assert ens(critic_json(5), critic_json(4), critic_json(4)).passed
    assert not ens(critic_json(4), critic_json(4), critic_json(3)).passed  # mean 3.67
    assert not ens(critic_json(5, True), critic_json(5, True), critic_json(5)).passed
    assert ens(critic_json(5, True), critic_json(5), critic_json(5)).passed  # single fatal vote is outvoted
    assert ens(critic_json(5), "broken").rejection_reasons == ["insufficient_critics:1"]
    one_low = json.loads(critic_json(5))
    one_low["scores"]["sfx_quality"] = 1
    low = ens(json.dumps(one_low), json.dumps(one_low), critic_json(5))
    assert any(r.startswith("sfx_quality_below") for r in low.rejection_reasons)


def test_agreement_stats_and_fleiss_kappa():
    assert r3.fleiss_kappa([[True, True, True], [False, False, False]] * 3) == 1.0
    assert r3.fleiss_kappa([[True, False]]) is not None
    models = ("a", "b", "c")
    ensembles = [
        r3.EnsembleVerdict(f"e{i}", [r3.parse_critic(m, critic_json(3 + (i % 3))) for m in models])
        for i in range(6)
    ]
    stats = r3.agreement_stats(ensembles, models)
    assert stats["episodes_with_all_models"] == 6
    assert stats["pass_vote_unanimity"] == 1.0
    assert stats["pairwise"]["a vs b"]["pearson_overall_mean"] == 1.0
    assert stats["per_criterion"]["english_lettering"]["exact_agreement_rate"] == 1.0


# --------------------------------------------------------------------------- contamination & splits


def protected_scene(text: str, en: str) -> ComicScene:
    return ComicScene(
        scene_id="pc_ep99_p01_ko", episode_id="pc_ep99", page_num=1, source_lang="ko", target_lang="en",
        source="peppercarrot", license="CC-BY-4.0", attribution="x", split="eval",
        bubbles=[Bubble(id="b01", order=1, text_src=text, char_budget=80, reference_en=en)],
        characters=[CharacterSpec(id="p", name_src="후추", name_en="Pepper")],
    )


def test_contamination_filter_drops_episode_with_one_copied_bubble():
    clean_req, dirty_req = req_for("ko", 0), req_for("ko", 1)
    clean = r3.episode_to_scenes(fake_episode(clean_req, variant=1), clean_req).scenes
    dirty = r3.episode_to_scenes(fake_episode(dirty_req, variant=2), dirty_req).scenes
    leaked = "이 물약은 절대로 마시면 안 된다고 말했잖아요!"
    dirty[3].bubbles[2].text_src = leaked
    protected = {"eval": [protected_scene(leaked, "I told you never to drink this potion!")]}
    bad, report = r3.contamination_filter({clean_req.episode_id: clean, dirty_req.episode_id: dirty}, protected)
    assert bad == {dirty_req.episode_id}
    assert report["levels"]["bubble"]["n_exact"] >= 1
    assert r3.protected_proper_nouns(protected) == {"후추", "pepper"}


def test_contamination_filter_catches_english_reference_copy():
    req = req_for("zh")
    scenes = r3.episode_to_scenes(fake_episode(req), req).scenes
    en = "Thanks for inviting us all the way out here, friend!"
    scenes[0].bubbles[1].reference_en = en
    bad, _ = r3.contamination_filter({req.episode_id: scenes}, {"eval": [protected_scene("완전히 다른 문장입니다", en)]})
    assert bad == {req.episode_id}


def test_splits_are_whole_episode_90_10_and_never_eval():
    ids = [r.episode_id for r in r3.plan_requests(40)]
    splits = r3.assign_splits(ids)
    assert set(splits.values()) == {"train", "val"}
    for lang in r3.LANGS:
        mine = [e for e in ids if f"_{lang}_r3_" in e]
        assert sum(splits[e] == "val" for e in mine) == 4
    assert splits == r3.assign_splits(reversed(ids))


def test_canonical_digest_matches_frozen_eval_sets():
    for name, prefix in (("eval.jsonl", "f3249dc8"), ("fresh_eval.jsonl", "53b4ab08")):
        path = ROOT / "data" / "built" / "comicloc-scenes" / name
        if not path.exists():
            pytest.skip("built eval sets not present")
        loaded = r3.load_protected({name: path}, {name: prefix})
        assert loaded[name]
    with pytest.raises(ValueError):
        r3.load_protected({"eval": ROOT / "data/built/comicloc-scenes/eval.jsonl"}, {"eval": "00000000"})


def test_load_env_file_only_sets_requested_keys(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# c\nOPENAI_API_KEY='sk-test'\nOTHER=1\nexport OPENROUTER_API_KEY=or-test\n")
    for k in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "OTHER"):
        monkeypatch.delenv(k, raising=False)
    r3.load_env_file(env, ("OPENAI_API_KEY", "OPENROUTER_API_KEY"))
    import os

    assert os.environ["OPENAI_API_KEY"] == "sk-test" and os.environ["OPENROUTER_API_KEY"] == "or-test"
    assert "OTHER" not in os.environ


# --------------------------------------------------------------------------- end-to-end with fake clients


class FakeGen:
    def __init__(self) -> None:
        self.calls = 0

    def chat(self, model, messages, *, temperature, max_tokens, extra_body=None):
        self.calls += 1
        text = messages[1]["content"]
        eid = text.split("`")[1]
        lang = eid.split("_r3_")[0].rsplit("_", 1)[-1]
        idx = int(eid.rsplit("_", 1)[-1])
        req = next(r for r in r3.plan_requests(idx + 1, langs=(lang,)) if r.episode_id == eid)
        ep = fake_episode(req, variant=idx * 7 + 1)
        if idx == 1:  # sparse page on both attempts -> gate rejection
            ep["pages"][0]["bubbles"] = ep["pages"][0]["bubbles"][:3]
        return r3.ChatResult(json.dumps(ep, ensure_ascii=False), {"prompt_tokens": 1000, "completion_tokens": 5000},
                             None, model, 0.0)


class FakeCritic:
    def chat(self, model, messages, *, temperature, max_tokens, extra_body=None):
        low = "_r3_0002" in messages[1]["content"]
        return r3.ChatResult(critic_json(3 if low else 5), {"prompt_tokens": 100, "completion_tokens": 50}, 0.001,
                             model, 0.0)


def test_run_corpus_end_to_end_offline(tmp_path):
    cfg = r3.CorpusConfig(out_dir=tmp_path / "r3", per_lang=4, keep_per_lang=40, workers=4)
    protected = {"eval": [protected_scene("완전히 다른 문장입니다 정말로요", "A totally unrelated sentence here.")]}
    gen = FakeGen()
    manifest = r3.run_corpus(cfg, gen, FakeCritic(), protected, log=lambda *a, **k: None)
    # per language: idx0 + idx3 kept, idx1 gate-rejected (after retry), idx2 critic-rejected
    assert manifest["episodes_requested"] == 12 and manifest["episodes_kept"] == 6
    assert manifest["status_counts"] == {"kept_candidate": 6, "rejected_gate": 3, "rejected_critic": 3}
    assert gen.calls == 15  # 12 first attempts + 3 gate retries
    rows = [json.loads(line) for line in (cfg.out_dir / "scenes.jsonl").read_text().splitlines()]
    assert len(rows) == 6 * r3.N_PAGES and all(r["split"] in ("train", "val") for r in rows)
    assert audit_rows(rows, sample_size=len(rows)).ok
    critic = json.loads((cfg.out_dir / "openrouter_critic_report.json").read_text())
    assert critic["episodes_judged"] == 9 and critic["episodes_passed"] == 6
    assert set(critic["per_model"]) == set(r3.CRITIC_MODELS)
    contam = json.loads((cfg.out_dir / "contamination_report.json").read_text())
    assert contam["final"]["clean"] and contam["final"]["scene_n_exact"] == 0 and contam["final"]["bubble_n_near"] == 0
    # Rerun is idempotent and free: everything comes from the cache.
    again = r3.run_corpus(cfg, gen, FakeCritic(), protected, log=lambda *a, **k: None)
    assert gen.calls == 15 and again["kept_episodes"] == manifest["kept_episodes"]


# --------------------------------------------------------------------------- the committed corpus


@pytest.mark.skipif(not (CORPUS / "scenes.jsonl").exists(), reason="R3 corpus not generated yet")
def test_committed_corpus_is_valid_and_clean():
    rows = [json.loads(line) for line in (CORPUS / "scenes.jsonl").read_text(encoding="utf-8").splitlines()]
    assert audit_rows(rows, sample_size=len(rows)).ok
    scenes = [ComicScene.from_dict(r) for r in rows]
    assert {s.split for s in scenes} <= {"train", "val"}
    by_ep: dict[str, set[str]] = {}
    for s in scenes:
        by_ep.setdefault(s.episode_id, set()).add(s.split)
        assert s.generator_model == "gpt-4.1" and s.generation_prompt_version == "r3-frontier-v1"
        assert r3.BUBBLES_PER_PAGE[0] <= len(s.bubbles) <= r3.BUBBLES_PER_PAGE[1]
        assert r3.SFX_PER_PAGE[0] <= len(s.sfx) <= r3.SFX_PER_PAGE[1]
    assert all(len(v) == 1 for v in by_ep.values())
    report = json.loads((CORPUS / "contamination_report.json").read_text())
    assert report["final"]["clean"]
    assert all(report["final"][k] == 0 for k in report["final"] if k.endswith(("_exact", "_near")))
