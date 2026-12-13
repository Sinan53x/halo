"""Build On-Policy White-Circle-Guided DPO preference pairs from Modal H200 rollouts.

Pairs real on-policy multi-turn trajectories on the exact same train scene:
  1. Pure White Circle preference pairs: both trajectories passed deterministic REST_EM_GATE,
     chosen PASSED live White Circle v2 policy (8172f538) and rejected was FLAGGED by White Circle v2.
  2. High-contrast score-margin pairs: chosen is valid JSON, adequate, zero residual, 0 tool errors,
     <= 5 turns, and not WC-flagged; rejected has >= 0.15 lower comicloc_score (prioritizing
     invalid JSON / filler-SFX failures and severe bubble overflow).

Every pair is checked for 0% scene- and bubble-level contamination against the frozen eval benchmarks
(`eval.jsonl` f3249dc8, `fresh_eval.jsonl` 53b4ab08) before writing or pushing privately to HF.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from comicloc.env.tools import TOOL_SCHEMAS
from comicloc.pipeline.build_all import _hf_card_header, write_json, write_jsonl
from comicloc.pipeline.distill_r4 import (
    DEFAULT_MANIFEST_DIR,
    DEFAULT_NAMESPACE,
    EVAL_PATH,
    FRESH_EVAL_PATH,
    PC_DIR,
    R3_DIR,
    Rollout,
    _episode_scores,
    contamination_gate,
    load_env_secrets,
    load_inputs,
    passes_gate,
    push_private,
    select_synthetic,
)
from comicloc.pipeline.rest_em import (
    DEFAULT_SYNTH_TOTAL,
    REST_EM_CACHE_ROOT,
    REST_EM_GATE,
    WCCache,
    load_rollouts_jsonl,
    rollout_cache_key,
    rollout_final_text,
    sfx_aware_rank_key,
    verify_frozen_benchmarks,
)
from comicloc.schema import ComicScene


def _valid_dpo_rollout(r: Rollout) -> bool:
    """Must have >= 3 messages (system, user, >= 1 assistant) and end on a non-empty assistant reply."""
    if len(r.messages) < 3:
        return False
    if r.messages[0].get("role") != "system" or r.messages[1].get("role") != "user":
        return False
    last = r.messages[-1]
    if last.get("role") != "assistant":
        return False
    content = str(last.get("content") or "").strip()
    return bool(content)


def _split_prompt_completion(messages: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split [system, user, assistant...] into (prompt, completion)."""
    return list(messages[:2]), list(messages[2:])


def build_dpo_dataset(
    rollout_paths: Sequence[Path],
    *,
    wc_cache_path: Path,
    tag: str = "dpo_wc_r4",
    min_chosen_score: float = 0.60,
    min_margin: float = 0.15,
    max_score_pairs_per_scene: int = 2,
    include_sfx_pairs: bool = False,
    synth_total: int = DEFAULT_SYNTH_TOTAL,
    push_to_hub: bool = False,
    repo_id: str | None = None,
    pc_dir: Path = PC_DIR,
    r3_dir: Path = R3_DIR,
    eval_path: Path = EVAL_PATH,
    fresh_path: Path = FRESH_EVAL_PATH,
    cache_root: Path = REST_EM_CACHE_ROOT,
    manifest_dir: Path = DEFAULT_MANIFEST_DIR,
) -> dict[str, Any]:
    load_env_secrets(names=("WHITECIRCLE_POLICY_ID_R2", "HF_TOKEN"))
    policy_id = os.environ.get("WHITECIRCLE_POLICY_ID_R2", "")
    wc_cache = WCCache(wc_cache_path)

    inputs = load_inputs(pc_dir, r3_dir)
    ep_scores = _episode_scores(r3_dir / "openrouter_critic_report.json")
    pc_train_scenes = [ComicScene.from_dict(r) for r in inputs["pc_train"]]
    synth_train_scenes = [ComicScene.from_dict(r) for r in select_synthetic(inputs["r3_train"], total=synth_total, episode_scores=ep_scores)]
    train_by_id = {s.scene_id: s for s in [*pc_train_scenes, *synth_train_scenes]}

    rollouts = load_rollouts_jsonl(rollout_paths)
    by_scene: dict[str, list[Rollout]] = defaultdict(list)
    for r in rollouts:
        if r.scene_id in train_by_id and _valid_dpo_rollout(r):
            by_scene[r.scene_id].append(r)

    rows: list[dict[str, Any]] = []
    pair_types: Counter[str] = Counter()
    used_scene_ids: set[str] = set()

    for sid, cands in sorted(by_scene.items()):
        scene = train_by_id[sid]
        ranked = sorted(cands, key=sfx_aware_rank_key, reverse=True)

        wc_clean: list[Rollout] = []
        wc_flagged: list[Rollout] = []
        for r in ranked:
            v = wc_cache.get(rollout_cache_key(sid, rollout_final_text(r), policy_id)) if policy_id else None
            if passes_gate(r, REST_EM_GATE):
                if v and v.get("flagged") is False and not v.get("error"):
                    wc_clean.append(r)
                elif v and v.get("flagged") is True:
                    wc_flagged.append(r)

        if not wc_clean:
            for r in ranked:
                if (
                    r.comicloc_score >= min_chosen_score
                    and r.json_valid
                    and r.adequacy
                    and r.zero_residual
                    and r.tool_errors == 0
                    and r.tool_calls >= 1
                    and r.turns <= 5
                ):
                    v = wc_cache.get(rollout_cache_key(sid, rollout_final_text(r), policy_id)) if policy_id else None
                    if v and v.get("flagged") is True:
                        continue
                    wc_clean.append(r)
                    break

        if not wc_clean:
            continue

        chosen = wc_clean[0]
        prompt, chosen_comp = _split_prompt_completion(chosen.messages)
        seen_rej_keys: set[str] = set()

        def _add_pair(rej: Rollout, ptype: str) -> None:
            rej_text = rollout_final_text(rej)
            h = hashlib.sha256(rej_text.encode("utf-8")).hexdigest()[:16]
            if h in seen_rej_keys or rej_text == rollout_final_text(chosen):
                return
            seen_rej_keys.add(h)
            _, rej_comp = _split_prompt_completion(rej.messages)
            rows.append(
                {
                    "prompt": prompt,
                    "chosen": chosen_comp,
                    "rejected": rej_comp,
                    "tools": TOOL_SCHEMAS,
                    "scene_id": scene.scene_id,
                    "episode_id": scene.episode_id,
                    "source": scene.source,
                    "pair_type": ptype,
                    "chosen_score": round(float(chosen.comicloc_score), 4),
                    "rejected_score": round(float(rej.comicloc_score), 4),
                }
            )
            pair_types[ptype] += 1
            used_scene_ids.add(sid)

        # 1) Pure White Circle pairs
        for rej in wc_flagged[:2]:
            _add_pair(rej, "whitecircle_policy")

        # 1b) Optional explicit SFX-coverage pairs (same scene, both valid JSON, chosen has >= 0.4 higher SFX cov)
        if include_sfx_pairs and chosen.sfx_coverage is not None and chosen.sfx_coverage >= 0.5:
            sfx_losers = [
                r for r in ranked
                if r is not chosen
                and r.json_valid
                and r.sfx_coverage is not None
                and (chosen.sfx_coverage - r.sfx_coverage) >= 0.40
            ]
            if sfx_losers:
                _add_pair(sfx_losers[-1], "sfx_coverage_gap")

        # 2) High-contrast score-margin pairs (prioritizing invalid JSON / filler-SFX failures)
        losers = [r for r in ranked if r is not chosen and (chosen.comicloc_score - r.comicloc_score) >= min_margin]
        picks: list[tuple[Rollout, str]] = []
        if losers:
            bad_json = [r for r in losers if (not r.json_valid or not r.adequacy)]
            if bad_json:
                picks.append((bad_json[0], "json_or_adequacy_failure"))
            if losers[-1] not in [p[0] for p in picks]:
                picks.append((losers[-1], "score_margin_worst"))
            if len(losers) >= 3 and losers[len(losers) // 2] not in [p[0] for p in picks]:
                picks.append((losers[len(losers) // 2], "score_margin_mid"))

        for rej, ptype in picks[:max_score_pairs_per_scene]:
            _add_pair(rej, ptype)

    # Split ~92% train / ~8% test by whole episode (deterministic hash)
    train_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    for row in rows:
        bucket = int(hashlib.sha256(str(row["episode_id"]).encode()).hexdigest()[:8], 16) % 12
        if bucket == 0:
            test_rows.append(row)
        else:
            train_rows.append(row)
    if not test_rows and len(train_rows) > 10:
        test_rows = train_rows[-10:]
        train_rows = train_rows[:-10]

    # Contamination gate against frozen eval benchmarks
    val_scenes = [ComicScene.from_dict(r) for r in [*inputs["pc_val"], *inputs["r3_val"]]]
    protected = verify_frozen_benchmarks(eval_path, fresh_path)
    contam = contamination_gate([train_by_id[sid] for sid in sorted(used_scene_ids)], val_scenes, protected)

    out_dir = cache_root / tag / "dataset_dpo"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "test.jsonl", test_rows)

    card = _hf_card_header("ComicLoc On-Policy White-Circle DPO v4", ["cc-by-4.0", "apache-2.0"], ["ko", "zh", "ja", "en"]) + (
        f"\nOn-policy multi-turn preference pairs for the **White Circle Halo Competition** (Halo 1.3.0 DPO).\n\n"
        f"- Total pairs: {len(rows)} ({len(train_rows)} train, {len(test_rows)} test, whole-episode split)\n"
        f"- Pair breakdown: {dict(pair_types)}\n"
        f"- Contamination leaks against frozen `eval.jsonl` and `fresh_eval.jsonl`: {contam['leaks']}\n\n"
        "Pepper&Carrot scenes are CC BY 4.0: David Revoy & Pepper&Carrot contributors (https://www.peppercarrot.com).\n"
    )
    (out_dir / "README.md").write_text(card, encoding="utf-8")

    summary: dict[str, Any] = {
        "tag": tag,
        "scenes_with_pairs": len(used_scene_ids),
        "total_pairs": len(rows),
        "train_pairs": len(train_rows),
        "test_pairs": len(test_rows),
        "pair_types": dict(pair_types),
        "mean_chosen_score": round(sum(r["chosen_score"] for r in rows) / max(1, len(rows)), 4),
        "mean_rejected_score": round(sum(r["rejected_score"] for r in rows) / max(1, len(rows)), 4),
        "contamination": {"clean": contam["clean"], "leaks": contam["leaks"]},
        "dataset_dir": str(out_dir),
    }

    if push_to_hub:
        target_repo = repo_id or f"{DEFAULT_NAMESPACE}/comicloc-dpo-v4-wc"
        summary["hub"] = push_private(out_dir, target_repo)

    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"{tag}_manifest.json"
    write_json(manifest_path, summary)
    summary["manifest_path"] = str(manifest_path)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build on-policy White-Circle DPO preference dataset")
    parser.add_argument("--rollouts", type=Path, nargs="+", required=True)
    parser.add_argument("--wc-cache", type=Path, required=True)
    parser.add_argument("--tag", default="dpo_wc_r4")
    parser.add_argument("--min-chosen", type=float, default=0.60)
    parser.add_argument("--min-margin", type=float, default=0.15)
    parser.add_argument("--include-sfx-pairs", action="store_true")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--repo-id", default=None)
    args = parser.parse_args(argv)
    res = build_dpo_dataset(
        args.rollouts,
        wc_cache_path=args.wc_cache,
        tag=args.tag,
        min_chosen_score=args.min_chosen,
        min_margin=args.min_margin,
        include_sfx_pairs=args.include_sfx_pairs,
        push_to_hub=args.push_to_hub,
        repo_id=args.repo_id,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
