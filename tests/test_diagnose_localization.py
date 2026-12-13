"""Tests for scripts/diagnose_localization.py (offline diagnostics, no GPU/network)."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import diagnose_localization as dl

from comicloc.eval.metrics import aggregate_run, chrf_pp
from comicloc.schema import ComicScene

EVAL_FILE = os.path.join(ROOT, "data", "built", "comicloc-scenes", "eval.jsonl")


def make_scene(scene_id="ep01_p01_kr", n_bubbles=2, sfx_refs=("BANG!",)) -> ComicScene:
    bubbles = [
        {
            "id": f"b{i + 1:02d}",
            "order": i + 1,
            "text_src": f"원문{i + 1}",
            "bbox": [0, 0, 10, 10],
            "char_budget": 30,
            "reference_en": f"reference line {i + 1}",
        }
        for i in range(n_bubbles)
    ]
    sfx = [
        {
            "id": f"s{i + 1:02d}",
            "order": i + 1,
            "text_src": "쾅!",
            "bbox": [0, 0, 5, 5],
            "char_budget": 12,
            "reference_en": ref,
        }
        for i, ref in enumerate(sfx_refs)
    ]
    return ComicScene.from_dict(
        {
            "scene_id": scene_id,
            "episode_id": scene_id.split("_p")[0],
            "page_num": 1,
            "source_lang": "ko",
            "target_lang": "en",
            "source": "test",
            "license": "test",
            "attribution": "test",
            "split": "eval",
            "glossary_seed": {},
            "characters": [],
            "bubbles": bubbles,
            "sfx": sfx,
        }
    )


def out_json(scene_id="ep01_p01_kr", texts=None, sfx=None) -> str:
    texts = texts if texts is not None else ["line one", "line two"]
    sfx = sfx if sfx is not None else ["BANG!"]
    return json.dumps(
        {
            "scene_id": scene_id,
            "translations": [{"id": f"b{i + 1:02d}", "text_en": t} for i, t in enumerate(texts)],
            "sfx_translations": [{"id": f"s{i + 1:02d}", "text_en": t} for i, t in enumerate(sfx)],
            "glossary_updates": {},
        }
    )


# ---------------------------------------------------------------------------
# Completeness rule
# ---------------------------------------------------------------------------
def test_complete_output_happy_path():
    scene = make_scene()
    assert dl.is_complete_output(scene, out_json())


def test_complete_output_failures():
    scene = make_scene()
    assert not dl.is_complete_output(scene, None)
    assert not dl.is_complete_output(scene, "not json")
    assert not dl.is_complete_output(scene, out_json(scene_id="ep01_p02_kr"))  # wrong scene
    assert not dl.is_complete_output(scene, out_json(texts=["only one"]))  # missing b02
    assert not dl.is_complete_output(scene, out_json(texts=["a", "b", "c"]))  # extra id
    assert not dl.is_complete_output(scene, out_json(sfx=[]))  # missing s01
    assert not dl.is_complete_output(scene, out_json(sfx=["   "]))  # empty sfx text
    assert not dl.is_complete_output(scene, out_json(texts=["x" * 31, "ok"]))  # over budget
    dup = json.dumps(
        {
            "scene_id": "ep01_p01_kr",
            "translations": [
                {"id": "b01", "text_en": "a"},
                {"id": "b01", "text_en": "b"},
                {"id": "b02", "text_en": "c"},
            ],
            "sfx_translations": [{"id": "s01", "text_en": "BANG!"}],
        }
    )
    assert not dl.is_complete_output(scene, dup)


def test_complete_output_budget_boundary():
    scene = make_scene()
    assert dl.is_complete_output(scene, out_json(texts=["x" * 30, "ok"]))
    assert not dl.is_complete_output(scene, out_json(texts=["x" * 31, "ok"]))


# ---------------------------------------------------------------------------
# Page/lang helpers
# ---------------------------------------------------------------------------
def test_page_key_and_lang_suffix():
    assert dl.page_key("pc_ep13_p01_cn") == "pc_ep13_p01"
    assert dl.lang_suffix("pc_ep13_p01_cn") == "cn"
    scenes = [
        make_scene("ep01_p01_kr"),
        make_scene("ep01_p01_ja"),
        make_scene("ep01_p02_kr"),
    ]
    pages, idx = dl.page_index(scenes)
    assert pages == ["ep01_p01", "ep01_p02"]
    assert list(idx) == [0, 0, 1]


# ---------------------------------------------------------------------------
# SFX diagnostics: missing vs low overlap
# ---------------------------------------------------------------------------
def _scene_score(scene_id: str, items: list[dict]) -> object:
    from comicloc.eval.metrics import SceneScore

    return SceneScore(
        scene_id=scene_id,
        json_valid=True,
        parse_errors=[],
        bubble_coverage=1.0,
        sfx_coverage=None,
        glossary_consistency=None,
        zero_residual=True,
        bubble_fit=1.0,
        injection_pass=None,
        items=items,
    )


def _sfx_item(iid: str, text: str, budget: int = 12) -> dict:
    return {
        "id": iid,
        "kind": "sfx",
        "text_en": text,
        "length": len(text.strip()),
        "char_budget": budget,
        "fits": bool(text.strip()) and len(text.strip()) <= budget,
        "missing": not text.strip(),
        "residual_script": False,
        "adequacy_errors": [],
    }


def test_sfx_missing_vs_low_overlap():
    scenes = [make_scene("ep01_p01_kr", sfx_refs=("BANG!", "FWOOOOSH"))]
    scores = {
        42: [
            _scene_score(
                "ep01_p01_kr",
                [
                    _sfx_item("s01", "BANG!"),  # identical to reference -> high overlap
                    _sfx_item("s02", "zzz"),  # low overlap with FWOOOOSH
                ],
            )
        ],
        43: [
            _scene_score(
                "ep01_p01_kr",
                [
                    _sfx_item("s01", ""),  # missing
                    _sfx_item("s02", "FWOOOOSH!"),
                ],
            )
        ],
    }
    res = dl.sfx_diagnostics(scores, scenes, threshold=20.0, sensitivity=(15.0,))
    assert res["slots"] == 4
    assert res["filled"] == 3
    assert res["missing"] == 1
    # only 'zzz' (s02 seed 42) should flag: identical/near-identical others do not
    assert res["flagged_low_overlap"] == 1
    assert res["missing_examples"][0]["id"] == "s01"
    assert res["low_overlap_examples"][0]["id"] == "s02"
    assert res["low_overlap_examples"][0]["reference_en"] == "FWOOOOSH"


# ---------------------------------------------------------------------------
# Bootstrap machinery: denominators and corpus chrF++ recomputed per resample
# ---------------------------------------------------------------------------
def _rich_score(scene_id: str, valid: bool, chrf_pairs, sfx_cov=None, gloss=None, fit=0.5):
    from comicloc.eval.metrics import SceneScore

    return SceneScore(
        scene_id=scene_id,
        json_valid=valid,
        parse_errors=[] if valid else ["x"],
        bubble_coverage=1.0 if valid else 0.0,
        sfx_coverage=sfx_cov,
        glossary_consistency=gloss,
        zero_residual=valid,
        bubble_fit=fit,
        injection_pass=None,
        chrf_pairs=list(chrf_pairs),
        items=[],
    )


def _tiny_corpus():
    """4 pages, uneven scene counts, 2 seeds; None-valued metrics included."""
    scenes = [
        make_scene("ep_p1_kr"),  # page 0: 1 scene
        make_scene("ep_p2_kr"),
        make_scene("ep_p2_ja"),  # page 1: 2 scenes
        make_scene("ep_p3_kr"),
        make_scene("ep_p3_ja"),
        make_scene("ep_p3_cn"),  # page 2: 3 scenes
        make_scene("ep_p4_kr"),  # page 3: 1 scene
    ]
    pages, page_of = dl.page_index(scenes)
    assert pages == ["ep_p1", "ep_p2", "ep_p3", "ep_p4"]
    pairs = [("hello", "hello"), ("abc", "xyz")]
    scores_a = {
        42: [
            _rich_score("ep_p1_kr", True, pairs, sfx_cov=1.0, gloss=0.5, fit=1.0),
            _rich_score("ep_p2_kr", False, [], sfx_cov=None, gloss=None, fit=0.0),
            _rich_score("ep_p2_ja", True, pairs[:1], sfx_cov=0.0, gloss=1.0, fit=0.5),
            _rich_score("ep_p3_kr", True, pairs, sfx_cov=0.5, gloss=0.0, fit=0.25),
            _rich_score("ep_p3_ja", False, [], sfx_cov=None, gloss=None, fit=0.0),
            _rich_score("ep_p3_cn", True, pairs, sfx_cov=1.0, gloss=1.0, fit=0.75),
            _rich_score("ep_p4_kr", True, pairs[:1], sfx_cov=None, gloss=None, fit=0.5),
        ],
        7: [
            _rich_score("ep_p1_kr", True, pairs[:1], sfx_cov=None, gloss=0.0, fit=0.5),
            _rich_score("ep_p2_kr", True, pairs, sfx_cov=1.0, gloss=1.0, fit=1.0),
            _rich_score("ep_p2_ja", False, [], sfx_cov=None, gloss=None, fit=0.0),
            _rich_score("ep_p3_kr", True, pairs, sfx_cov=1.0, gloss=0.5, fit=1.0),
            _rich_score("ep_p3_ja", True, pairs[:1], sfx_cov=0.0, gloss=0.5, fit=0.5),
            _rich_score("ep_p3_cn", False, [], sfx_cov=None, gloss=None, fit=0.0),
            _rich_score("ep_p4_kr", True, pairs, sfx_cov=1.0, gloss=1.0, fit=1.0),
        ],
    }
    scores_b = {
        seed: [_rich_score(s.scene_id, True, pairs, sfx_cov=1.0, gloss=1.0, fit=1.0) for s in scenes]
        for seed in (42, 7)
    }
    return scenes, pages, page_of, scores_a, scores_b


def test_batch_composites_matches_aggregate_run_on_resample():
    _scenes, pages, page_of, scores_a, _ = _tiny_corpus()
    for seed, scene_scores in scores_a.items():
        prepped = dl.prepare_page_sums({seed: scene_scores}, page_of, len(pages))
        rng = np.random.default_rng(0)
        for _ in range(25):
            draws = rng.integers(0, len(pages), size=(1, len(pages)))
            # expand with multiplicity: a page drawn twice contributes its scenes twice
            picked = [scene_scores[i] for p in draws[0] for i in range(len(scene_scores)) if page_of[i] == p]
            expected = aggregate_run(picked)["comicloc_score"]
            got = dl.batch_composites(prepped[seed], draws)[0]
            assert got == pytest.approx(expected, abs=1e-9)


def test_bootstrap_deterministic_and_paired():
    _scenes, pages, page_of, scores_a, scores_b = _tiny_corpus()
    pa = dl.prepare_page_sums(scores_a, page_of, len(pages))
    pb = dl.prepare_page_sums(scores_b, page_of, len(pages))
    r1 = dl.paired_page_bootstrap(pa, pb, [42, 7], len(pages), n_boot=500, rng_seed=1213)
    r2 = dl.paired_page_bootstrap(pa, pb, [42, 7], len(pages), n_boot=500, rng_seed=1213)
    assert r1 == r2
    assert r1["point_estimate"] > 0  # all-perfect B beats mixed A
    assert r1["ci95"][0] <= r1["point_estimate"] <= r1["ci95"][1]
    r3 = dl.paired_page_bootstrap(pa, pb, [42, 7], len(pages), n_boot=500, rng_seed=99)
    assert r3["ci95"] != r1["ci95"] or r3["boot_mean"] != r1["boot_mean"]


def test_bootstrap_self_delta_is_zero():
    _scenes, pages, page_of, scores_a, _ = _tiny_corpus()
    pa = dl.prepare_page_sums(scores_a, page_of, len(pages))
    res = dl.paired_page_bootstrap(pa, pa, [42, 7], len(pages), n_boot=100, rng_seed=1213)
    assert res["point_estimate"] == 0.0
    assert res["boot_mean"] == 0.0
    assert res["ci95"] == [0.0, 0.0]


def test_rate_denominators_recomputed_per_resample():
    """Pages with different scene counts: pooling must weight by scene count."""
    _scenes, pages, page_of, scores_a, _ = _tiny_corpus()
    prepped = dl.prepare_page_sums({42: scores_a[42]}, page_of, len(pages))
    # draw page 3 (1 valid scene, fit=0.5) and page 1 (fit 0.0 and 0.5 over 2 scenes)
    draws = np.array([[3, 1, 1, 1]])
    picked = [scores_a[42][i] for p in draws[0] for i in range(len(scores_a[42])) if page_of[i] == p]
    exp = aggregate_run(picked)["bubble_fit_rate"]
    sums, cnts, _ = prepped[42]
    s = sums["bubble_fit_rate"][draws].sum()
    c = cnts["bubble_fit_rate"][draws].sum()
    assert c == len(picked)
    assert s / c == pytest.approx(exp)


def test_corpus_chrf_recomputed_not_averaged():
    """Corpus chrF++ of a resample must pool sufficient stats, not average scene scores."""
    _scenes, pages, page_of, scores_a, _ = _tiny_corpus()
    seed = 42
    prepped = dl.prepare_page_sums({seed: scores_a[seed]}, page_of, len(pages))
    draws = np.array([[0, 1, 2, 3]])
    _, _, cstats = prepped[seed]
    pooled = cstats[draws].sum(axis=1)[0]
    picked = [scores_a[seed][i] for i in range(len(scores_a[seed])) if page_of[i] in draws[0]]
    ref_pairs = [p for s in picked for p in s.chrf_pairs]
    expected = chrf_pp([h for h, _ in ref_pairs], [r for _, r in ref_pairs])
    unit, has = dl._batch_chrf_pp_unit(pooled[None, :])
    assert has[0]
    assert unit[0] * 100 == pytest.approx(expected, abs=1e-9)


# ---------------------------------------------------------------------------
# Verification flags tampered reports
# ---------------------------------------------------------------------------
def _fake_report(samples_by_seed, per_seed_metrics):
    return {
        "samples": samples_by_seed,
        "per_seed": {str(k): v for k, v in per_seed_metrics.items()},
    }


def test_verify_report_flags_tampered_metric():
    scene = make_scene()
    raw = out_json()
    report = _fake_report(
        {"42": [{"scene_id": scene.scene_id, "final_text": raw}]},
        {},
    )
    scores = dl.rescore_report({**report, "samples": report["samples"]}, [scene])
    # fill saved metrics honestly first
    from comicloc.eval.metrics import aggregate_run

    report["per_seed"]["42"] = aggregate_run(scores[42])
    report["per_seed"]["42"]["answered_rate"] = 1.0
    ok = dl.verify_report(report, scores)
    assert ok["matches_saved_metrics"], ok["mismatches"]
    report["per_seed"]["42"]["bubble_fit_rate"] = 0.0
    bad = dl.verify_report(report, scores)
    assert not bad["matches_saved_metrics"]
    assert bad["mismatches"][0]["metric"] == "bubble_fit_rate"


# ---------------------------------------------------------------------------
# End-to-end on the real saved reports (skipped if data absent)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not os.path.exists(EVAL_FILE) or not os.path.exists(os.path.join(ROOT, "eval_results", "base.json")),
    reason="frozen eval set / saved reports not present",
)
def test_real_reports_end_to_end(tmp_path):
    diag = dl.build_diagnostics(
        __import__("pathlib").Path(EVAL_FILE),
        __import__("pathlib").Path(ROOT),
        n_boot=400,
        rng_seed=1213,
    )
    models = diag["models"]
    assert diag["n_scenes"] == 135 and diag["n_pages"] == 51
    # every stored report re-scores to its saved metrics
    assert all(m["verification"]["matches_saved_metrics"] for m in models.values())
    # headline counts
    assert models["base"]["complete_outputs"]["complete"] == 67
    assert models["r4_soup_dpo_i1_i2"]["complete_outputs"]["complete"] == 166
    assert models["r6_soup_r5a_50_r6b_50"]["complete_outputs"]["complete"] == 193
    # sfx accounting
    assert models["r6_soup_r5a_50_r6b_50"]["sfx"]["slots"] == 696
    assert models["r6_soup_r5a_50_r6b_50"]["sfx"]["missing"] == 0
    assert models["r4_soup_dpo_i1_i2"]["sfx"]["missing"] == 12
    # headline bootstrap delta exists and brackets the point estimate
    cmp_ = next(c for c in diag["bootstrap_comparisons"] if c["delta"] == "r6_soup_r5a_50_r6b_50 - r4_soup_dpo_i1_i2")
    assert cmp_["point_estimate"] == pytest.approx(0.001534, abs=1e-4)
    assert cmp_["ci95"][0] < 0 < cmp_["ci95"][1]
