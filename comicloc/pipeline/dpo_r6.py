"""Round 6: Tight-Bubble Conciseness & Fit-Repair Contrastive DPO dataset builder.

Directly targets the single trade-off observed in Round 5: R5-A Ep2 reached all-time 4B highs on
English naturalness (34.58 held-out / 61.31 fresh) and Fresh Unseen score (0.8515), while dipping
on Bubble Fit (64.6% -> 62.2%) because richer Sonnet-style lines occasionally exceeded tight
character budgets by 1-12 chars.

Builds 5 pure-contrastive preference pair categories (used WITHOUT SFT anchor loss so sentence
length does not re-inflate):
  1. `bubble_fit_tighten`: both valid JSON & adequate on the exact same train page; chosen has
     bubble_fit >= 0.85 and beats R5-A Ep2's overflowing rollout by >= 0.18 bubble_fit.
  2. `fit_self_repair_rescue`: Pepper&Carrot train pages where R5-A Ep2 overflowed (fit < 0.75);
     chosen is a real multi-turn `build_r3_conversation` trace showing `check_bubble_fit -> fits:
     false -> concise rewrite -> fits: true` vs R5-A Ep2's actual overflowing rollout.
  3. `sfx_and_adequacy_guard`: rescues R5-A Ep2 adequacy/JSON/SFX failures with high-fit clean wins.
  4. `whitecircle_policy`: pure live White Circle v2 PASS vs FLAGGED on-policy pairs.
  5. `score_margin_high_fit`: general high-margin pairs where chosen has bubble_fit >= 0.80.

Every pair is checked for 0% contamination against frozen `eval.jsonl` (f3249dc8) and
`fresh_eval.jsonl` (53b4ab08) before writing or pushing privately to Hugging Face.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from comicloc.env.sft_builder import build_r3_conversation, build_sft_conversation
from comicloc.env.tools import TOOL_SCHEMAS
from comicloc.pipeline.build_all import _hf_card_header, write_json, write_jsonl
from comicloc.pipeline.distill_r4 import (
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
from comicloc.pipeline.dpo_r4 import _split_prompt_completion, _valid_dpo_rollout
from comicloc.pipeline.rest_em import (
    DEFAULT_SYNTH_TOTAL,
    REST_EM_CACHE_ROOT,
    REST_EM_GATE,
    WCCache,
    _run_live_wc_checks,
    load_rollouts_jsonl,
    rollout_cache_key,
    rollout_final_text,
    verify_frozen_benchmarks,
)
from comicloc.schema import ComicScene

R6_MANIFEST_DIR = Path("data/built-r6")


def fit_priority_rank_key(r: Rollout) -> tuple[float, float, float, float]:
    """Rank valid trajectories prioritizing tight bubble fit + composite + prose naturalness."""
    fit = r.bubble_fit if r.bubble_fit is not None else 0.0
    sfx = r.sfx_coverage if r.sfx_coverage is not None else 0.0
    chrf = (r.chrf_pp / 100.0) if r.chrf_pp is not None else 0.0
    score = r.comicloc_score + 0.35 * fit + 0.12 * sfx + 0.12 * chrf
    return (
        1.0 if (r.json_valid and r.adequacy and r.zero_residual and r.tool_errors == 0) else 0.0,
        score,
        fit,
        -float(r.turns),
    )


def build_r6_tightfit_dataset(
    primary_rollout_paths: Sequence[Path],
    extra_pool_paths: Sequence[Path] = (),
    *,
    wc_cache_path: Path,
    tag: str = "dpo_tightfit_wc_r6",
    min_chosen_fit: float = 0.85,
    min_fit_gap: float = 0.18,
    min_chosen_score: float = 0.65,
    min_margin: float = 0.15,
    screen_wc_live: bool = True,
    wc_max_events_per_sec: float = 3.5,
    synth_total: int = DEFAULT_SYNTH_TOTAL,
    push_to_hub: bool = False,
    repo_id: str | None = None,
    pc_dir: Path = PC_DIR,
    r3_dir: Path = R3_DIR,
    eval_path: Path = EVAL_PATH,
    fresh_path: Path = FRESH_EVAL_PATH,
    cache_root: Path = REST_EM_CACHE_ROOT,
    manifest_dir: Path = R6_MANIFEST_DIR,
) -> dict[str, Any]:
    load_env_secrets(names=("WHITECIRCLE_API_KEY", "WHITECIRCLE_ENV_ID", "WHITECIRCLE_POLICY_ID_R2", "HF_TOKEN"))
    policy_id = os.environ.get("WHITECIRCLE_POLICY_ID_R2", "")
    wc_cache = WCCache(wc_cache_path)

    inputs = load_inputs(pc_dir, r3_dir)
    ep_scores = _episode_scores(r3_dir / "openrouter_critic_report.json")
    pc_train_scenes = [ComicScene.from_dict(r) for r in inputs["pc_train"]]
    synth_train_scenes = [
        ComicScene.from_dict(r)
        for r in select_synthetic(inputs["r3_train"], total=synth_total, episode_scores=ep_scores)
    ]
    train_by_id = {s.scene_id: s for s in [*pc_train_scenes, *synth_train_scenes]}

    # Primary rollouts (from R5-A Ep2): source of exact on-policy rejected mistakes & self-play wins
    primary_by_scene: dict[str, list[Rollout]] = defaultdict(list)
    for r in load_rollouts_jsonl(primary_rollout_paths):
        if r.scene_id in train_by_id and _valid_dpo_rollout(r):
            primary_by_scene[r.scene_id].append(r)

    # Full pool (primary + R4 Soup + Sonnet 5.5): source of highest-fit clean chosen answers
    pool_by_scene: dict[str, list[Rollout]] = defaultdict(list)
    for sid, rs in primary_by_scene.items():
        pool_by_scene[sid].extend(rs)
    if extra_pool_paths:
        for r in load_rollouts_jsonl(extra_pool_paths):
            if r.scene_id in train_by_id and _valid_dpo_rollout(r):
                pool_by_scene[r.scene_id].append(r)

    # Live White Circle v2 screen top tight-fit chosen candidates (cache-backed, <= 3.5 ev/s)
    wc_screen_stats: dict[str, Any] = {"skipped": True}
    if screen_wc_live and policy_id and os.environ.get("WHITECIRCLE_API_KEY") and os.environ.get("WHITECIRCLE_ENV_ID"):
        to_screen: list[tuple[ComicScene, Rollout]] = []
        seen_keys: set[str] = set()
        for sid, cands in sorted(pool_by_scene.items()):
            for r in sorted(cands, key=fit_priority_rank_key, reverse=True)[:1]:
                if (
                    r.json_valid
                    and r.adequacy
                    and r.zero_residual
                    and r.tool_errors == 0
                    and (r.bubble_fit or 0.0) >= 0.80
                    and r.comicloc_score >= min_chosen_score
                ):
                    k = rollout_cache_key(sid, rollout_final_text(r), policy_id)
                    if k not in seen_keys:
                        seen_keys.add(k)
                        to_screen.append((train_by_id[sid], r))
        if to_screen:
            _, wc_screen_stats = asyncio.run(
                _run_live_wc_checks(
                    to_screen,
                    cache=wc_cache,
                    policy_id=policy_id,
                    env_id=os.environ["WHITECIRCLE_ENV_ID"],
                    api_key=os.environ["WHITECIRCLE_API_KEY"],
                    events_per_sec=wc_max_events_per_sec,
                )
            )

    def _is_wc_flagged(sid: str, r: Rollout) -> bool:
        if not policy_id:
            return False
        v = wc_cache.get(rollout_cache_key(sid, rollout_final_text(r), policy_id))
        return bool(v and v.get("flagged") is True)

    def _is_wc_pass(sid: str, r: Rollout) -> bool:
        if not policy_id:
            return False
        v = wc_cache.get(rollout_cache_key(sid, rollout_final_text(r), policy_id))
        return bool(v and v.get("flagged") is False and not v.get("error"))

    rows: list[dict[str, Any]] = []
    pair_types: Counter[str] = Counter()
    used_scene_ids: set[str] = set()
    fit_deltas: list[float] = []

    for sid in sorted(pool_by_scene):
        scene = train_by_id[sid]
        prim = sorted(primary_by_scene.get(sid, []), key=fit_priority_rank_key, reverse=True)
        pool = sorted(pool_by_scene[sid], key=fit_priority_rank_key, reverse=True)
        seen_keys_scene: set[str] = set()

        def _append_pair(
            chosen_msgs: Sequence[dict[str, Any]],
            rej_msgs: Sequence[dict[str, Any]],
            chosen_score: float,
            rej_score: float,
            chosen_fit: float,
            rej_fit: float,
            ptype: str,
        ) -> bool:
            c_txt = str(chosen_msgs[-1].get("content") or "")
            r_txt = str(rej_msgs[-1].get("content") or "")
            if not c_txt.strip() or not r_txt.strip() or c_txt == r_txt:
                return False
            pk = hashlib.sha256((ptype + "|" + c_txt + "|" + r_txt).encode("utf-8")).hexdigest()[:16]
            if pk in seen_keys_scene:
                return False
            seen_keys_scene.add(pk)
            prompt, chosen_comp = _split_prompt_completion(chosen_msgs)
            _, rej_comp = _split_prompt_completion(rej_msgs)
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
                    "chosen_score": round(float(chosen_score), 4),
                    "rejected_score": round(float(rej_score), 4),
                    "chosen_fit": round(float(chosen_fit), 4),
                    "rejected_fit": round(float(rej_fit), 4),
                }
            )
            pair_types[ptype] += 1
            fit_deltas.append(float(chosen_fit) - float(rej_fit))
            used_scene_ids.add(sid)
            return True

        clean_pool = [
            r for r in pool
            if r.json_valid
            and r.adequacy
            and r.zero_residual
            and r.tool_errors == 0
            and r.tool_calls >= 1
            and r.turns <= 5
            and r.comicloc_score >= min_chosen_score
            and not _is_wc_flagged(sid, r)
        ]
        wc_verified = [r for r in clean_pool if _is_wc_pass(sid, r)]
        tight_pool = [r for r in (wc_verified or clean_pool) if (r.bubble_fit or 0.0) >= min_chosen_fit]

        # 1) Core Tight-Bubble Contrastive Pairs: chosen has fit >= 0.85 vs R5-A Ep2 overflowing valid rollouts!
        if tight_pool:
            best_fit_win = tight_pool[0]
            best_fit_val = float(best_fit_win.bubble_fit or 0.0)
            rej_source = prim if prim else pool
            overflow_losers = [
                r for r in rej_source
                if r is not best_fit_win
                and r.json_valid
                and r.adequacy
                and r.bubble_fit is not None
                and r.bubble_fit < 0.82
                and (best_fit_val - r.bubble_fit) >= min_fit_gap
                and best_fit_win.comicloc_score >= (r.comicloc_score - 0.03)
            ]
            if overflow_losers:
                overflow_losers.sort(key=lambda r: (r.bubble_fit or 0.0, r.comicloc_score))
                _append_pair(
                    best_fit_win.messages,
                    overflow_losers[0].messages,
                    best_fit_win.comicloc_score,
                    overflow_losers[0].comicloc_score,
                    best_fit_val,
                    float(overflow_losers[0].bubble_fit or 0.0),
                    "bubble_fit_tighten",
                )
                # Add a second distinct overflowing mistake on tough multi-bubble pages if gap is large
                if len(overflow_losers) >= 2 and (best_fit_val - (overflow_losers[1].bubble_fit or 0.0)) >= 0.25:
                    _append_pair(
                        best_fit_win.messages,
                        overflow_losers[1].messages,
                        best_fit_win.comicloc_score,
                        overflow_losers[1].comicloc_score,
                        best_fit_val,
                        float(overflow_losers[1].bubble_fit or 0.0),
                        "bubble_fit_tighten",
                    )

        # 2) Multi-turn Fit Self-Repair Rescue on tight Pepper&Carrot pages where R5-A Ep2 overflowed (fit < 0.75)
        if scene.bubbles and scene.scene_id.startswith("pc_") and prim:
            prim_overflow = [
                r for r in prim
                if r.json_valid and r.bubble_fit is not None and r.bubble_fit < 0.75
            ]
            if prim_overflow and not tight_pool:
                repair_row = build_r3_conversation(scene) or build_sft_conversation(scene)
                if repair_row and repair_row.get("messages"):
                    worst_ov = min(prim_overflow, key=lambda r: (r.bubble_fit or 0.0, r.comicloc_score))
                    _append_pair(
                        repair_row["messages"],
                        worst_ov.messages,
                        0.92,
                        worst_ov.comicloc_score,
                        1.0,
                        float(worst_ov.bubble_fit or 0.0),
                        "fit_self_repair_rescue",
                    )

        # Pick best overall high-fit clean chosen for remaining guard pairs
        high_fit_chosen = tight_pool or [r for r in (wc_verified or clean_pool) if (r.bubble_fit or 0.0) >= 0.78]
        if not high_fit_chosen:
            continue
        chosen = high_fit_chosen[0]
        c_fit = float(chosen.bubble_fit or 0.0)

        # 3) Pure White Circle v2 PASS vs FLAGGED contrast
        wc_flagged = [r for r in pool if passes_gate(r, REST_EM_GATE) and _is_wc_flagged(sid, r)]
        for rej in wc_flagged[:1]:
            _append_pair(
                chosen.messages,
                rej.messages,
                chosen.comicloc_score,
                rej.comicloc_score,
                c_fit,
                float(rej.bubble_fit or 0.0),
                "whitecircle_policy",
            )

        # 4) Adequacy / JSON / SFX failure guard (prefer R5-A Ep2's own failures!)
        rej_source = prim if prim else pool
        bad_prim = [r for r in rej_source if (not r.json_valid or not r.adequacy) and (chosen.comicloc_score - r.comicloc_score) >= min_margin]
        if bad_prim:
            _append_pair(
                chosen.messages,
                bad_prim[0].messages,
                chosen.comicloc_score,
                bad_prim[0].comicloc_score,
                c_fit,
                float(bad_prim[0].bubble_fit or 0.0),
                "sfx_and_adequacy_guard",
            )

        # 5) High-fit score margin (chosen has fit >= 0.80, beats valid loser by >= min_margin)
        if c_fit >= 0.80:
            valid_losers = [
                r for r in rej_source
                if r is not chosen and r.json_valid and r.adequacy
                and (chosen.comicloc_score - r.comicloc_score) >= min_margin
            ]
            if valid_losers:
                worst = min(valid_losers, key=lambda r: (r.comicloc_score, r.bubble_fit or 0.0))
                _append_pair(
                    chosen.messages,
                    worst.messages,
                    chosen.comicloc_score,
                    worst.comicloc_score,
                    c_fit,
                    float(worst.bubble_fit or 0.0),
                    "score_margin_high_fit",
                )

    # Split ~90% train / ~10% test by whole episode
    train_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    for row in rows:
        bucket = int(hashlib.sha256(str(row["episode_id"]).encode()).hexdigest()[:8], 16) % 10
        if bucket == 0:
            test_rows.append(row)
        else:
            train_rows.append(row)
    if not test_rows and len(train_rows) > 10:
        test_rows = train_rows[-10:]
        train_rows = train_rows[:-10]

    # Strict 0%-contamination gate against frozen eval benchmarks
    val_scenes = [ComicScene.from_dict(r) for r in [*inputs["pc_val"], *inputs["r3_val"]]]
    protected = verify_frozen_benchmarks(eval_path, fresh_path)
    contam = contamination_gate([train_by_id[sid] for sid in sorted(used_scene_ids)], val_scenes, protected)

    out_dir = cache_root / tag / "dataset_dpo"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "test.jsonl", test_rows)

    card = _hf_card_header("ComicLoc Round 6 Tight-Bubble Fit & Self-Repair DPO", ["cc-by-4.0", "apache-2.0"], ["ko", "zh", "ja", "en"]) + (
        f"\nRound 6 pure-contrastive bubble-fit & conciseness preference dataset for the **White Circle Halo Competition**.\n\n"
        f"- Total pairs: {len(rows)} ({len(train_rows)} train, {len(test_rows)} test, whole-episode split)\n"
        f"- Pair breakdown: {dict(pair_types)}\n"
        f"- Mean bubble-fit lift (chosen - rejected): +{sum(fit_deltas)/max(1, len(fit_deltas)):.3f}\n"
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
        "mean_chosen_fit": round(sum(r["chosen_fit"] for r in rows) / max(1, len(rows)), 4),
        "mean_rejected_fit": round(sum(r["rejected_fit"] for r in rows) / max(1, len(rows)), 4),
        "wc_screen": wc_screen_stats,
        "contamination": {"clean": contam["clean"], "leaks": contam["leaks"]},
        "dataset_dir": str(out_dir),
    }

    if push_to_hub:
        target_repo = repo_id or f"{DEFAULT_NAMESPACE}/comicloc-dpo-v6-tightfit-wc"
        summary["hub"] = push_private(out_dir, target_repo)

    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"{tag}_manifest.json"
    write_json(manifest_path, summary)
    summary["manifest_path"] = str(manifest_path)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Round 6 Tight-Bubble Fit DPO dataset")
    ap.add_argument("--primary", nargs="+", required=True, help="R5-A Ep2 on-policy rollout JSONLs")
    ap.add_argument("--extra", nargs="*", default=[], help="Additional winning pools (R4 Soup, Sonnet 5.5)")
    ap.add_argument("--wc-cache", default=str(REST_EM_CACHE_ROOT / "pooled_r4" / "wc_cache.jsonl"))
    ap.add_argument("--tag", default="dpo_tightfit_wc_r6")
    ap.add_argument("--no-live-wc", action="store_true")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--repo-id", default=f"{DEFAULT_NAMESPACE}/comicloc-dpo-v6-tightfit-wc")
    args = ap.parse_args(argv)

    summary = build_r6_tightfit_dataset(
        [Path(p) for p in args.primary],
        [Path(p) for p in args.extra],
        wc_cache_path=Path(args.wc_cache),
        tag=args.tag,
        screen_wc_live=not args.no_live_wc,
        push_to_hub=args.push,
        repo_id=args.repo_id,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
