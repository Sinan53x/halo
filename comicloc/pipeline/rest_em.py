"""Round 4 On-Policy ReST-EM + Live White Circle v2 Filtering Pipeline.

Turns on-policy K-rollout generations from our 4B model (produced on Modal H200 by
``scripts/modal_rest_em.py --stage rollouts``) into paired refinement datasets:

* ``det``: Best-of-K on-policy trajectories passing the strict quality & tool-discipline gate,
  ranked with an SFX-coverage and bubble-fit bonus so the student closes the gap to frontier models.
* ``wc``: same deterministic gate PLUS live White Circle v2 policy PASS (``WHITECIRCLE_POLICY_ID_R2``,
  rate-limited <= 3.5 events/s, persistently cached in ``~/.cache/comicloc/rest_em/``).

Reuses the exact rollout schema, tool-replay verification, contamination gate, and private HF upload
helpers from :mod:`comicloc.pipeline.distill_r4`.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from comicloc.env.tools import TOOL_SCHEMAS
from comicloc.pipeline.build_all import ROOT, _hf_card_header, read_jsonl, write_json, write_jsonl
from comicloc.pipeline.distill_r4 import (
    DEFAULT_MANIFEST_DIR,
    DEFAULT_NAMESPACE,
    EVAL_PATH,
    EXPECTED_EVAL_SHA,
    FRESH_EVAL_PATH,
    PC_DIR,
    R3_DIR,
    SEED,
    Gate,
    Rollout,
    _episode_scores,
    adversarial_rows,
    adversarial_scenes,
    canonical_sha,
    contamination_gate,
    distilled_row,
    gate_failures,
    gold_row,
    load_env_secrets,
    load_inputs,
    passes_gate,
    push_private,
    replay_mix,
    row_stats,
    select_synthetic,
    upsample_plan,
)
from comicloc.schema import ComicScene

REST_EM_CACHE_ROOT = Path.home() / ".cache" / "comicloc" / "rest_em"
DEFAULT_SYNTH_TOTAL = 240
DEFAULT_SEEDS = (101, 102, 103, 104, 105, 106)
DEFAULT_WC_EPS = 3.5

# Strict quality gate for on-policy rollouts (kept slightly sharper on fit & coverage than teacher distill
# while keeping min_tool_calls >= 1 and turns <= 5 to prevent turn bloat or tool skipping).
REST_EM_GATE = Gate(
    max_turns=5,
    min_bubble_coverage=0.90,
    min_bubble_fit=0.70,
    min_glossary=0.85,
    min_comicloc_score=0.75,
    min_tool_calls=1,
)


def sfx_aware_rank_key(r: Rollout) -> tuple[float, float, int, int]:
    """Rank passing on-policy rollouts with an explicit SFX coverage + bubble fit bonus.

    SFX coverage is the single largest remaining gap between ComicLoc 4B and Claude Sonnet 5.5,
    so breaking ties and slight score margins in favor of higher SFX coverage and bubble fit
    directly lifts the hardest sub-metrics without compromising overall composite score.
    """
    sfx = float(r.sfx_coverage) if r.sfx_coverage is not None else 0.0
    blended = float(r.comicloc_score) + 0.08 * sfx + 0.04 * float(r.bubble_fit)
    return (round(blended, 6), round(float(r.reward_composite), 6), -int(r.turns), -int(r.seed))


def rollout_final_text(r: Rollout) -> str:
    """Extract the final assistant answer text from a stored Rollout's messages."""
    for msg in reversed(r.messages):
        if msg.get("role") == "assistant" and not msg.get("tool_calls"):
            return str(msg.get("content") or "")
    return ""


def rollout_cache_key(scene_id: str, final_text: str, policy_id: str) -> str:
    payload = f"{policy_id}|{scene_id}|{final_text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class WCCache:
    """Append-only JSONL cache for White Circle policy verdicts so reruns cost 0 API calls."""

    def __init__(self, path: Path):
        self.path = path
        self._entries: dict[str, dict[str, Any]] = {}
        if path.is_file():
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "key" in rec:
                        self._entries[rec["key"]] = rec

    def get(self, key: str) -> dict[str, Any] | None:
        return self._entries.get(key)

    def put(self, key: str, scene_id: str, flagged: bool | None, error: str | None) -> dict[str, Any]:
        rec = {
            "key": key,
            "scene_id": scene_id,
            "flagged": flagged,
            "error": error,
            "ts": round(time.time(), 1),
        }
        self._entries[key] = rec
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec


def load_rollouts_jsonl(paths: Sequence[Path]) -> list[Rollout]:
    """Load and deduplicate Rollout records from one or more rollouts.jsonl files."""
    valid_fields = set(Rollout.__dataclass_fields__)
    out: list[Rollout] = []
    seen: set[tuple[str, int, str]] = set()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"rollouts file not found: {path}")
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError:
                    continue
                source_tag = str(raw.get("source_model") or path.stem)
                dedup_key = (str(raw.get("scene_id")), int(raw.get("seed", 0)), source_tag)
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)
                filtered = {k: v for k, v in raw.items() if k in valid_fields}
                out.append(Rollout(**filtered))
    return out


def verify_frozen_benchmarks(eval_path: Path = EVAL_PATH, fresh_path: Path = FRESH_EVAL_PATH) -> dict[str, list[ComicScene]]:
    """Verify frozen benchmark canonical SHA-256 prefixes and return ComicScene lists."""
    protected: dict[str, list[ComicScene]] = {}
    for name, path in (("eval", eval_path), ("fresh_eval", fresh_path)):
        rows = read_jsonl(path)
        sha = canonical_sha(rows)
        if not sha.startswith(EXPECTED_EVAL_SHA[name]):
            raise RuntimeError(f"{path} digest {sha[:12]} does not match frozen {EXPECTED_EVAL_SHA[name]}")
        protected[name] = [ComicScene.from_dict(r) for r in rows]
    return protected


def prepare_train_scenes(
    out_path: Path,
    *,
    synth_total: int = DEFAULT_SYNTH_TOTAL,
    pc_dir: Path = PC_DIR,
    r3_dir: Path = R3_DIR,
    eval_path: Path = EVAL_PATH,
    fresh_path: Path = FRESH_EVAL_PATH,
) -> dict[str, Any]:
    """Assemble leak-checked train scenes (all P&C train + top-critic R3 synthetic train) for H200 rollouts."""
    inputs = load_inputs(pc_dir, r3_dir)
    ep_scores = _episode_scores(r3_dir / "openrouter_critic_report.json")
    synth_rows = select_synthetic(inputs["r3_train"], total=synth_total, episode_scores=ep_scores)
    train_raw = list(inputs["pc_train"]) + list(synth_rows)
    train_scenes = [ComicScene.from_dict(r) for r in train_raw]
    val_scenes = [ComicScene.from_dict(r) for r in [*inputs["pc_val"], *inputs["r3_val"]]]
    protected = verify_frozen_benchmarks(eval_path, fresh_path)
    contam = contamination_gate(train_scenes, val_scenes, protected)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_path, train_raw)
    return {
        "out_path": str(out_path),
        "pc_train": len(inputs["pc_train"]),
        "r3_synth_train": len(synth_rows),
        "total_train_scenes": len(train_raw),
        "contamination_clean": contam["clean"],
        "leaks": contam["leaks"],
    }


async def _run_live_wc_checks(
    candidates: Sequence[tuple[ComicScene, Rollout]],
    *,
    cache: WCCache,
    policy_id: str,
    env_id: str,
    api_key: str,
    events_per_sec: float = DEFAULT_WC_EPS,
    max_retries: int = 4,
    timeout: float = 30.0,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run live rate-limited White Circle v2 checks on uncached candidates."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import whitecircle as wc  # type: ignore[import-not-found]
    from audit_wc_trajectories import MAX_EVENTS_PER_SEC, RecordingLimiter, audit_events, check_paced, verdict

    if events_per_sec > MAX_EVENTS_PER_SEC:
        raise ValueError(f"events_per_sec={events_per_sec} exceeds safe cap {MAX_EVENTS_PER_SEC}")

    results: dict[str, dict[str, Any]] = {}
    to_call: list[tuple[str, ComicScene, str]] = []
    for scene, r in candidates:
        ft = rollout_final_text(r)
        key = rollout_cache_key(scene.scene_id, ft, policy_id)
        cached = cache.get(key)
        if cached is not None:
            results[key] = cached
        elif ft.strip():
            to_call.append((key, scene, ft))

    stats = {"requests": 0, "events_sent": 0, "retries": 0, "cache_hits": len(results), "live_checks": len(to_call)}
    if not to_call:
        return results, stats

    limiter = RecordingLimiter(events_per_sec)
    client = wc.AsyncWhiteCircle(api_key=api_key, environment_id=env_id)
    try:
        for i, (key, scene, ft) in enumerate(to_call, 1):
            events, scored_id = audit_events(wc, scene, ft)
            try:
                batch = await check_paced(
                    client, wc, events, limiter, max_retries=max_retries, timeout=timeout, stats=stats
                )
                by_id = {res.event_id: res for res in batch.results}
                flagged, err = verdict(by_id.get(scored_id), policy_id)
            except Exception as exc:  # noqa: BLE001
                flagged, err = None, f"{type(exc).__name__}: {str(exc)[:160]}"
            results[key] = cache.put(key, scene.scene_id, flagged, err)
            if i % 25 == 0 or i == len(to_call):
                passed = sum(1 for v in results.values() if v.get("flagged") is False)
                print(f"[rest-em/wc] {i}/{len(to_call)} live checks, total clean={passed}/{len(results)}", flush=True)
    finally:
        await client.close()

    stats["max_events_in_1s"] = limiter.max_events_in_window(1.0)
    return results, stats


def filter_and_build(
    rollout_paths: Sequence[Path],
    *,
    tag: str,
    mode: str = "det",
    gate: Gate = REST_EM_GATE,
    synth_total: int = DEFAULT_SYNTH_TOTAL,
    teacher_label: str = "on_policy_rest_em_r4",
    wc_events_per_sec: float = DEFAULT_WC_EPS,
    wc_top_k_per_scene: int = 2,
    wc_evaluator: Any | None = None,
    dry_run: bool = False,
    push_to_hub: bool = False,
    repo_id: str | None = None,
    pc_dir: Path = PC_DIR,
    r3_dir: Path = R3_DIR,
    eval_path: Path = EVAL_PATH,
    fresh_path: Path = FRESH_EVAL_PATH,
    cache_root: Path = REST_EM_CACHE_ROOT,
    manifest_dir: Path = DEFAULT_MANIFEST_DIR,
    no_gold_fallback: bool = False,
) -> dict[str, Any]:
    """Filter on-policy rollouts (det or wc) and assemble Arrow-clean train/validation JSONLs."""
    if mode not in ("det", "wc"):
        raise ValueError(f"mode must be 'det' or 'wc', got {mode!r}")

    inputs = load_inputs(pc_dir, r3_dir)
    ep_scores = _episode_scores(r3_dir / "openrouter_critic_report.json")
    pc_train_scenes = [ComicScene.from_dict(r) for r in inputs["pc_train"]]
    synth_train_raw = select_synthetic(inputs["r3_train"], total=synth_total, episode_scores=ep_scores)
    synth_train_scenes = [ComicScene.from_dict(r) for r in synth_train_raw]
    all_train_by_id = {s.scene_id: s for s in [*pc_train_scenes, *synth_train_scenes]}

    rollouts = load_rollouts_jsonl(rollout_paths)
    by_scene: dict[str, list[Rollout]] = defaultdict(list)
    fail_reasons: Counter[str] = Counter()
    for r in rollouts:
        if r.scene_id not in all_train_by_id:
            continue  # never admit a non-train scene
        by_scene[r.scene_id].append(r)
        fail_reasons.update(gate_failures(r, gate))

    # Pre-rank deterministic passers per scene
    det_passing_by_scene: dict[str, list[Rollout]] = {}
    for sid, cands in by_scene.items():
        passing = sorted((r for r in cands if passes_gate(r, gate)), key=sfx_aware_rank_key, reverse=True)
        if passing:
            det_passing_by_scene[sid] = passing

    wc_stats: dict[str, Any] = {"enabled": mode == "wc", "dry_run": dry_run}
    passing_by_scene: dict[str, list[Rollout]] = dict(det_passing_by_scene)

    if mode == "wc":
        wc_candidates: list[tuple[ComicScene, Rollout]] = []
        for sid, passing in det_passing_by_scene.items():
            for r in passing[: max(1, wc_top_k_per_scene)]:
                wc_candidates.append((all_train_by_id[sid], r))

        wc_cache = WCCache(cache_root / tag / "wc_cache.jsonl")
        if wc_evaluator is not None:
            verdicts, call_stats = wc_evaluator(wc_candidates, wc_cache)
            policy_id = str(call_stats.get("policy_id", "mock-policy"))
        elif dry_run:
            policy_id = "dry-run-policy"
            verdicts = {
                rollout_cache_key(s.scene_id, rollout_final_text(r), policy_id): {
                    "flagged": False,
                    "error": None,
                }
                for s, r in wc_candidates
            }
            call_stats = {"requests": 0, "events_sent": 0, "cache_hits": 0, "live_checks": 0}
        else:
            load_env_secrets(names=("WHITECIRCLE_API_KEY", "WHITECIRCLE_ENV_ID", "WHITECIRCLE_POLICY_ID_R2", "HF_TOKEN"))
            api_key = os.environ.get("WHITECIRCLE_API_KEY", "")
            env_id = os.environ.get("WHITECIRCLE_ENV_ID", "")
            policy_id = os.environ.get("WHITECIRCLE_POLICY_ID_R2", "")
            if not (api_key and env_id and policy_id):
                raise RuntimeError("WHITECIRCLE_API_KEY, WHITECIRCLE_ENV_ID, WHITECIRCLE_POLICY_ID_R2 are required for --mode wc")
            verdicts, call_stats = asyncio.run(
                _run_live_wc_checks(
                    wc_candidates,
                    cache=wc_cache,
                    policy_id=policy_id,
                    env_id=env_id,
                    api_key=api_key,
                    events_per_sec=wc_events_per_sec,
                )
            )

        wc_checked = 0
        wc_passed = 0
        wc_flagged = 0
        wc_errors = 0
        filtered_by_scene: dict[str, list[Rollout]] = {}
        for sid, passing in det_passing_by_scene.items():
            clean: list[Rollout] = []
            for r in passing[: max(1, wc_top_k_per_scene)]:
                key = rollout_cache_key(sid, rollout_final_text(r), policy_id)
                v = verdicts.get(key)
                wc_checked += 1
                if v and v.get("flagged") is False and not v.get("error"):
                    wc_passed += 1
                    clean.append(r)
                elif v and v.get("flagged") is True:
                    wc_flagged += 1
                else:
                    wc_errors += 1
            if clean:
                filtered_by_scene[sid] = clean
        passing_by_scene = filtered_by_scene
        wc_stats.update(
            {
                "candidates_checked": wc_checked,
                "passed": wc_passed,
                "flagged": wc_flagged,
                "errors": wc_errors,
                "flag_rate": round(wc_flagged / max(1, wc_checked), 4),
                "pass_rate": round(wc_passed / max(1, wc_checked), 4),
                **call_stats,
            }
        )

    # Assemble Pepper&Carrot rows + upsample kept on-policy trajectories
    pc_rows: list[dict[str, Any]] = []
    pc_kept: list[tuple[ComicScene, list[Rollout]]] = []
    for scene in pc_train_scenes:
        passing = passing_by_scene.get(scene.scene_id, [])
        if passing:
            row = distilled_row(scene, passing[0], teacher=f"{teacher_label}_{mode}")
            row["sft_demo"] = f"rest_em_{mode}"
            pc_rows.append(row)
            pc_kept.append((scene, passing))
        else:
            if not no_gold_fallback:
                row = gold_row(scene)
                if row is not None:
                    pc_rows.append(row)

    # Assemble Synthetic rows (prefer on-policy passing trajectory, else gold)
    synth_rows: list[dict[str, Any]] = []
    synth_on_policy = 0
    for scene in synth_train_scenes:
        passing = passing_by_scene.get(scene.scene_id, [])
        if passing:
            row = distilled_row(scene, passing[0], teacher=f"{teacher_label}_{mode}")
            row["sft_demo"] = f"rest_em_{mode}"
            synth_rows.append(row)
            synth_on_policy += 1
        elif not no_gold_fallback:
            row = gold_row(scene, distill_source="gold_synthetic_r3")
            if row is not None:
                synth_rows.append(row)

    # Upsample top kept P&C scenes to maintain ~62-68% P&C share (2nd distinct trajectory first)
    n_extra = upsample_plan(len(pc_rows), len(pc_kept), len(synth_rows))
    ranked_pc = sorted(pc_kept, key=lambda sp: sfx_aware_rank_key(sp[1][0]), reverse=True)
    second_pc = [(s, p[1]) for s, p in ranked_pc if len(p) > 1]
    extra_pc: list[dict[str, Any]] = []
    for scene, r in second_pc[:n_extra]:
        row = distilled_row(scene, r, copy_index=1, teacher=f"{teacher_label}_{mode}")
        row["sft_demo"] = f"rest_em_{mode}"
        extra_pc.append(row)
    for scene, r in [(s, p[0]) for s, p in ranked_pc][: max(0, n_extra - len(extra_pc))]:
        row = distilled_row(scene, r, copy_index=1, teacher=f"{teacher_label}_{mode}")
        row["sft_demo"] = f"rest_em_{mode}"
        extra_pc.append(row)

    comic_rows = pc_rows + extra_pc + synth_rows
    adv_count = round(len(comic_rows) * 0.12 / (1.0 - 0.12))
    adv_scenes = adversarial_scenes([*inputs["pc_train"], *synth_train_raw], adv_count, SEED + 404)
    adv_built = adversarial_rows(adv_scenes)
    train_rows = replay_mix(comic_rows + adv_built, seed=SEED + 404)

    # Validation split: clean val scenes only
    val_scenes = [ComicScene.from_dict(r) for r in [*inputs["pc_val"], *inputs["r3_val"]]]
    val_rows = [r for s in val_scenes if (r := gold_row(s, distill_source="gold_val")) is not None]

    # Strict 0% contamination gate against frozen benchmarks
    protected = verify_frozen_benchmarks(eval_path, fresh_path)
    contam = contamination_gate([*pc_train_scenes, *synth_train_scenes, *adv_scenes], val_scenes, protected)

    # Write dataset to cache (outside repo)
    dataset_dir = cache_root / tag / f"dataset_{mode}"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(dataset_dir / "train.jsonl", train_rows)
    write_jsonl(dataset_dir / "validation.jsonl", val_rows)

    kept_rollouts = [p[0] for _, p in pc_kept]
    mean_sfx_kept = (
        round(sum(r.sfx_coverage for r in kept_rollouts if r.sfx_coverage is not None) / max(1, sum(r.sfx_coverage is not None for r in kept_rollouts)), 4)
        if kept_rollouts
        else None
    )
    stats = row_stats(train_rows)
    summary = {
        "tag": tag,
        "mode": mode,
        "rollout_files": [str(p) for p in rollout_paths],
        "rollouts_loaded": len(rollouts),
        "gate": asdict(gate),
        "pc_scenes_on_policy": len(pc_kept),
        "pc_scenes_gold_fallback": len(pc_rows) - len(pc_kept),
        "pc_upsample_extra": len(extra_pc),
        "synth_scenes_on_policy": synth_on_policy,
        "synth_scenes_gold_fallback": len(synth_rows) - synth_on_policy,
        "mean_kept_comicloc_score": round(sum(r.comicloc_score for r in kept_rollouts) / len(kept_rollouts), 4) if kept_rollouts else None,
        "mean_kept_sfx_coverage": mean_sfx_kept,
        "mean_kept_turns": round(sum(r.turns for r in kept_rollouts) / len(kept_rollouts), 3) if kept_rollouts else None,
        "gate_failure_reasons": dict(fail_reasons.most_common(12)),
        "whitecircle": wc_stats,
        "train_stats": stats,
        "val_rows": len(val_rows),
        "contamination": {"clean": contam["clean"], "leaks": contam["leaks"]},
        "dataset_dir": str(dataset_dir),
    }

    card = _hf_card_header(f"ComicLoc ReST-EM v4 ({mode})", ["cc-by-4.0", "apache-2.0"], ["ko", "zh", "ja", "en"]) + (
        f"\nRound 4 on-policy ReST-EM (`mode={mode}`) refinement corpus for the **White Circle Halo Competition**.\n\n"
        f"- On-policy Pepper&Carrot scenes kept: {len(pc_kept)} (+ {len(extra_pc)} upsampled copies)\n"
        f"- On-policy synthetic scenes kept: {synth_on_policy}\n"
        f"- Total train rows: {len(train_rows)}, validation rows: {len(val_rows)}, mean turns: {stats['mean_turns']}\n"
        f"- Contamination leaks against frozen `eval.jsonl` and `fresh_eval.jsonl`: {contam['leaks']}\n\n"
        "Pepper&Carrot scenes are CC BY 4.0: David Revoy & Pepper&Carrot contributors (https://www.peppercarrot.com).\n"
    )
    (dataset_dir / "README.md").write_text(card, encoding="utf-8")

    if push_to_hub and not dry_run:
        load_env_secrets(names=("HF_TOKEN",))
        target_repo = repo_id or f"{DEFAULT_NAMESPACE}/comicloc-rest-em-v4-{mode}"
        summary["hub"] = push_private(dataset_dir, target_repo)

    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"rest_em_{tag}_{mode}_manifest.json"
    write_json(manifest_path, summary)
    summary["manifest_path"] = str(manifest_path)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ComicLoc Round 4 On-Policy ReST-EM dataset filter & builder")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare-scenes", help="Build leak-checked train_scenes.jsonl for Modal H200 rollouts")
    p_prep.add_argument("--out", type=Path, default=REST_EM_CACHE_ROOT / "train_scenes.jsonl")
    p_prep.add_argument("--synth-total", type=int, default=DEFAULT_SYNTH_TOTAL)

    p_filt = sub.add_parser("filter", help="Filter on-policy rollouts (det or wc) and build ReST-EM SFT dataset")
    p_filt.add_argument("--rollouts", type=Path, nargs="+", required=True)
    p_filt.add_argument("--tag", required=True)
    p_filt.add_argument("--mode", choices=("det", "wc"), default="det")
    p_filt.add_argument("--wc-eps", type=float, default=DEFAULT_WC_EPS)
    p_filt.add_argument("--dry-run", action="store_true")
    p_filt.add_argument("--no-gold-fallback", action="store_true")
    p_filt.add_argument("--push-to-hub", action="store_true")
    p_filt.add_argument("--repo-id", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "prepare-scenes":
        print(json.dumps(prepare_train_scenes(args.out, synth_total=args.synth_total), indent=2))
        return 0
    res = filter_and_build(
        args.rollouts,
        tag=args.tag,
        mode=args.mode,
        wc_events_per_sec=args.wc_eps,
        dry_run=args.dry_run,
        no_gold_fallback=args.no_gold_fallback,
        push_to_hub=args.push_to_hub,
        repo_id=args.repo_id,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
