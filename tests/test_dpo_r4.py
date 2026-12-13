"""Offline unit tests for Round 4 On-Policy White-Circle DPO pair builder."""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from comicloc.env.sft_builder import build_sft_conversation
from comicloc.pipeline.build_all import read_jsonl, write_jsonl
from comicloc.pipeline.distill_r4 import Rollout
from comicloc.pipeline.dpo_r4 import build_dpo_dataset
from comicloc.pipeline.rest_em import WCCache, rollout_cache_key, rollout_final_text
from comicloc.schema import ComicScene


def _make_rollout(scene: ComicScene, seed: int, *, score: float, json_valid: bool = True, adequacy: bool = True,
                  sfx_cov: float = 0.5, suffix: str = "") -> dict:
    gold = build_sft_conversation(scene, enable_continuity_repair=False)
    assert gold is not None
    msgs = [dict(m) for m in gold["messages"]]
    if suffix:
        msgs[-1] = {**msgs[-1], "content": str(msgs[-1]["content"]) + suffix}
    r = Rollout(
        scene_id=scene.scene_id,
        seed=seed,
        status="ok",
        turns=4,
        tool_calls=4,
        tool_errors=0,
        dropped_tool_calls=0,
        json_valid=json_valid,
        adequacy=adequacy,
        zero_residual=True,
        bubble_coverage=1.0 if json_valid else 0.0,
        sfx_coverage=sfx_cov,
        bubble_fit=0.9 if json_valid else 0.0,
        glossary_consistency=1.0 if json_valid else 0.0,
        chrf_pp=60.0 if json_valid else 10.0,
        comicloc_score=score,
        reward_composite=score,
        reward_gates=[] if json_valid else ["json_invalid"],
        messages=msgs,
    )
    d = r.__dict__.copy()
    d["source_model"] = "unit"
    return d


def test_build_dpo_dataset_whitecircle_sfx_and_json_pairs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("WHITECIRCLE_POLICY_ID_R2", "pol-test")
    pc_train = [ComicScene.from_dict(r) for r in read_jsonl(REPO / "data/peppercarrot/train.jsonl")][:15]
    eligible = [s for s in pc_train if build_sft_conversation(s, enable_continuity_repair=False) is not None][:5]
    assert len(eligible) >= 4

    wc_cache = WCCache(tmp_path / "wc_cache.jsonl")
    rows = []
    for s in eligible:
        good = _make_rollout(s, 101, score=0.88, sfx_cov=0.9, suffix=" ")
        wc_bad = _make_rollout(s, 102, score=0.84, sfx_cov=0.8, suffix="  ")
        sfx_bad = _make_rollout(s, 103, score=0.78, sfx_cov=0.0, suffix="   ")
        json_bad = _make_rollout(s, 104, score=0.10, json_valid=False, adequacy=False, sfx_cov=0.0, suffix=" bad")
        rows.extend([good, wc_bad, sfx_bad, json_bad])
        wc_cache.put(rollout_cache_key(s.scene_id, rollout_final_text(Rollout(**{k: v for k, v in good.items() if k != "source_model"})), "pol-test"), s.scene_id, False, None)
        wc_cache.put(rollout_cache_key(s.scene_id, rollout_final_text(Rollout(**{k: v for k, v in wc_bad.items() if k != "source_model"})), "pol-test"), s.scene_id, True, None)

    rpath = tmp_path / "rollouts.jsonl"
    write_jsonl(rpath, rows)

    res = build_dpo_dataset(
        [rpath],
        wc_cache_path=tmp_path / "wc_cache.jsonl",
        tag="unit_dpo",
        include_sfx_pairs=True,
        synth_total=12,
        cache_root=tmp_path / "cache",
        manifest_dir=tmp_path / "manifests",
    )
    assert res["contamination"]["clean"] is True
    assert res["contamination"]["leaks"] == 0
    assert res["pair_types"]["whitecircle_policy"] == len(eligible)
    assert res["pair_types"]["sfx_coverage_gap"] == len(eligible)
    assert res["pair_types"]["json_or_adequacy_failure"] == len(eligible)
    assert res["mean_chosen_score"] > res["mean_rejected_score"]
