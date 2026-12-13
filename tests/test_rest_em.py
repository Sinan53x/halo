"""Offline unit tests for Round 4 On-Policy ReST-EM + White Circle v2 filtering."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from comicloc.env.sft_builder import build_sft_conversation
from comicloc.pipeline.build_all import read_jsonl, write_jsonl
from comicloc.pipeline.distill_r4 import Rollout, validate_sft_row
from comicloc.pipeline.rest_em import (
    REST_EM_GATE,
    WCCache,
    filter_and_build,
    load_rollouts_jsonl,
    prepare_train_scenes,
    rollout_cache_key,
    rollout_final_text,
    sfx_aware_rank_key,
)
from comicloc.schema import ComicScene


def _sample_rollout(scene: ComicScene, seed: int, *, comicloc_score: float = 0.86, sfx_coverage: float = 0.5,
                    bubble_fit: float = 0.9, turns: int = 4, tool_calls: int = 4) -> dict:
    gold = build_sft_conversation(scene, enable_continuity_repair=False)
    assert gold is not None
    r = Rollout(
        scene_id=scene.scene_id,
        seed=seed,
        status="ok",
        turns=turns,
        tool_calls=tool_calls,
        tool_errors=0,
        dropped_tool_calls=0,
        json_valid=True,
        adequacy=True,
        zero_residual=True,
        bubble_coverage=1.0,
        sfx_coverage=sfx_coverage,
        bubble_fit=bubble_fit,
        glossary_consistency=1.0,
        chrf_pp=60.0,
        comicloc_score=comicloc_score,
        reward_composite=comicloc_score,
        reward_gates=[],
        messages=gold["messages"],
    )
    d = r.__dict__.copy()
    d["source_model"] = "test_model"
    return d


def test_sfx_aware_rank_key_prefers_higher_sfx_on_close_composite() -> None:
    low_sfx = Rollout("s1", 101, turns=4, tool_calls=3, json_valid=True, adequacy=True, zero_residual=True,
                      bubble_coverage=1.0, sfx_coverage=0.0, bubble_fit=0.85, comicloc_score=0.84, reward_composite=0.84)
    high_sfx = Rollout("s1", 102, turns=4, tool_calls=3, json_valid=True, adequacy=True, zero_residual=True,
                       bubble_coverage=1.0, sfx_coverage=1.0, bubble_fit=0.85, comicloc_score=0.83, reward_composite=0.83)
    assert sfx_aware_rank_key(high_sfx) > sfx_aware_rank_key(low_sfx)


def test_wc_cache_roundtrip_and_dedup(tmp_path: Path) -> None:
    cache_file = tmp_path / "wc_cache.jsonl"
    c1 = WCCache(cache_file)
    k = rollout_cache_key("sc1", '{"ok": true}', "pol-1")
    assert c1.get(k) is None
    c1.put(k, "sc1", False, None)
    c2 = WCCache(cache_file)
    rec = c2.get(k)
    assert rec is not None and rec["flagged"] is False and rec["scene_id"] == "sc1"


def test_prepare_train_scenes_zero_contamination(tmp_path: Path) -> None:
    out = tmp_path / "train_scenes.jsonl"
    res = prepare_train_scenes(out, synth_total=12)
    assert res["contamination_clean"] is True
    assert res["leaks"] == 0
    assert res["r3_synth_train"] == 12
    assert res["total_train_scenes"] == res["pc_train"] + 12
    rows = read_jsonl(out)
    assert all(r["split"] == "train" for r in rows)


def test_filter_and_build_det_vs_wc_paired_ablation(tmp_path: Path) -> None:
    pc_train = [ComicScene.from_dict(r) for r in read_jsonl(REPO / "data/peppercarrot/train.jsonl")][:10]
    eligible = [s for s in pc_train if build_sft_conversation(s, enable_continuity_repair=False) is not None][:6]
    assert len(eligible) >= 4

    rollout_rows = []
    for i, s in enumerate(eligible):
        rollout_rows.append(_sample_rollout(s, 101, comicloc_score=0.88, sfx_coverage=0.8))
        rollout_rows.append(_sample_rollout(s, 102, comicloc_score=0.82, sfx_coverage=0.4))
    rollouts_file = tmp_path / "rollouts.jsonl"
    write_jsonl(rollouts_file, rollout_rows)

    # Det mode keeps all eligible scenes on-policy
    det_res = filter_and_build(
        [rollouts_file],
        tag="unit_test",
        mode="det",
        synth_total=12,
        cache_root=tmp_path / "cache",
        manifest_dir=tmp_path / "manifests",
    )
    assert det_res["contamination"]["clean"] is True
    assert det_res["pc_scenes_on_policy"] == len(eligible)
    det_train = read_jsonl(Path(det_res["dataset_dir"]) / "train.jsonl")
    assert len(det_train) > 0
    for row in det_train:
        if row["row_type"] != "replay":
            assert validate_sft_row(row) == []
        else:
            assert row["tools"] == []

    # WC mode with mock evaluator that flags the first 2 eligible scenes
    flagged_sids = {eligible[0].scene_id, eligible[1].scene_id}

    def mock_wc(candidates, cache):
        verdicts = {}
        for scene, r in candidates:
            k = rollout_cache_key(scene.scene_id, rollout_final_text(r), "mock-pol")
            verdicts[k] = {"flagged": scene.scene_id in flagged_sids, "error": None}
        return verdicts, {"policy_id": "mock-pol", "requests": len(candidates)}

    wc_res = filter_and_build(
        [rollouts_file],
        tag="unit_test",
        mode="wc",
        synth_total=12,
        wc_evaluator=mock_wc,
        cache_root=tmp_path / "cache",
        manifest_dir=tmp_path / "manifests",
    )
    assert wc_res["contamination"]["clean"] is True
    assert wc_res["pc_scenes_on_policy"] == len(eligible) - 2
    assert wc_res["whitecircle"]["flagged"] == 4  # 2 scenes x top-2 rollouts
    assert wc_res["whitecircle"]["passed"] == (len(eligible) - 2) * 2


def test_rest_em_config_is_valid_halo_sft_yaml() -> None:
    cfg_path = REPO / "configs/sft_qwen3_4b_rest_em_r4.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["learning_rate"] == pytest.approx(2.5e-5)
    assert cfg["report_to"] == "none"
    assert cfg["use_peft"] is True
    assert cfg["save_strategy"] == "epoch"
    assert cfg["dataset"] == ["HF_NAMESPACE/comicloc-rest-em-v4"]


def test_load_rollouts_deduplicates_scene_seed(tmp_path: Path) -> None:
    p = tmp_path / "r.jsonl"
    rec = {"scene_id": "s1", "seed": 101, "status": "ok", "source_model": "m1"}
    write_jsonl(p, [rec, rec])
    loaded = load_rollouts_jsonl([p])
    assert len(loaded) == 1
    assert REST_EM_GATE.min_tool_calls >= 1
