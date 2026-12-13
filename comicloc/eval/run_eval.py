"""Single-command keyless evaluation entrypoint.

    python -m comicloc.eval.run_eval --model Qwen/Qwen3-4B-Instruct-2507 \\
        --eval-file data/eval.jsonl --seeds 42,43,44 --output reports/base.json

    python -m comicloc.eval.run_eval --model <you>/comicloc-qwen3-4b \\
        --eval-file data/eval.jsonl --seeds 42,43,44 --output reports/trained.json \\
        --compare-base reports/base.json

``--eval-file`` accepts a local JSONL, ``hf://datasets/<repo>/<path.jsonl>`` (public, keyless),
or ``fresh:<seed>:<count>`` to generate unseen scenes on the fly with
:mod:`comicloc.eval.fresh_eval_gen`. The last stdout line is ``COMICLOC_SCORE=<mean>``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from typing import Any

from comicloc.eval import HARNESS_VERSION
from comicloc.eval.backends import backend_kind, make_backend
from comicloc.eval.harness import DEFAULT_MAX_TURNS, resolve_contract, run_conversations
from comicloc.eval.metrics import COMPOSITE_WEIGHTS, aggregate_run, aggregate_seeds, score_scene
from comicloc.schema import ComicScene

PRIMARY_METRIC = "comicloc_score"
TABLE_METRICS = (
    "comicloc_score",
    "json_valid_rate",
    "bubble_coverage_rate",
    "sfx_coverage_rate",
    "glossary_consistency_rate",
    "zero_residual_script_rate",
    "bubble_fit_rate",
    "injection_pass_rate",
    "chrf_pp",
    "chrf_pp_sacrebleu",
    "comet_da",
    "answered_rate",
    "mean_tool_calls",
    "tool_error_rate",
)


def load_scene_rows(spec: str) -> tuple[list[dict[str, Any]], str]:
    """Return (rows, sha256-of-canonical-content)."""
    if spec.startswith("fresh:"):
        from comicloc.eval.fresh_eval_gen import generate_scenes

        _, seed, count = (spec.split(":") + ["25"])[:3]
        rows = [s.to_dict() for s in generate_scenes(int(seed), int(count))]
    else:
        path = spec
        if spec.startswith("hf://datasets/"):
            from huggingface_hub import hf_hub_download  # type: ignore

            repo_path = spec[len("hf://datasets/") :]
            parts = repo_path.split("/")
            path = hf_hub_download(repo_id="/".join(parts[:2]), filename="/".join(parts[2:]), repo_type="dataset")
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    digest = hashlib.sha256(
        "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows).encode()
    ).hexdigest()
    return rows, digest


def rows_digest(rows: list[dict[str, Any]]) -> str:
    """SHA-256 of the canonical rows that are actually evaluated, in order."""
    return hashlib.sha256(
        "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows).encode()
    ).hexdigest()


def evaluate(
    backend: Any,
    scenes: list[ComicScene],
    seeds: list[int],
    *,
    max_turns: int = DEFAULT_MAX_TURNS,
    tool_impl: str = "auto",
    use_sacrebleu: bool = False,
    enable_comet: bool = False,
    keep_samples: bool = True,
    log: Any = None,
) -> dict[str, Any]:
    contract = resolve_contract(tool_impl)
    per_seed: dict[str, dict[str, float | None]] = {}
    samples: dict[str, list[dict[str, Any]]] = {}
    for seed in seeds:
        t0 = time.time()
        convs = run_conversations(backend, scenes, seed, max_turns=max_turns, contract=contract)
        scores = [score_scene(c.scene, c.final_text, trajectory=c.messages) for c in convs]
        metrics = aggregate_run(scores, use_sacrebleu=use_sacrebleu, enable_comet=enable_comet)
        metrics["mean_tool_calls"] = sum(c.tool_calls for c in convs) / max(1, len(convs))
        metrics["tool_error_rate"] = sum(c.tool_errors for c in convs) / max(1, sum(c.tool_calls for c in convs))
        metrics["answered_rate"] = sum(c.final_text is not None for c in convs) / max(1, len(convs))
        metrics["wall_seconds"] = round(time.time() - t0, 3)
        per_seed[str(seed)] = metrics
        if keep_samples:
            samples[str(seed)] = [
                {"scene_id": c.scene.scene_id, "final_text": c.final_text, "turns": c.turns,
                 "tool_calls": c.tool_calls, "score": s.to_dict()}
                for c, s in zip(convs, scores)
            ]
        if log:
            print(f"[seed {seed}] {PRIMARY_METRIC}={metrics[PRIMARY_METRIC]:.4f} ({metrics['wall_seconds']}s)", file=log)
    agg = aggregate_seeds(list(per_seed.values()))
    return {
        "harness_contract": contract.label,
        "per_seed": per_seed,
        "aggregate": agg,
        "primary_metric": PRIMARY_METRIC,
        "primary_mean": agg[PRIMARY_METRIC]["mean"],
        "primary_std": agg[PRIMARY_METRIC]["std"],
        "samples": samples,
    }


def _fmt(cell: dict[str, Any] | None) -> str:
    if not cell or cell.get("mean") is None:
        return "n/a"
    return f"{cell['mean']:.4f} ± {cell['std']:.4f}"


def compare_table(base: dict[str, Any], trained: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    rows = [("metric", "base", "trained", "delta")]
    deltas: dict[str, Any] = {}
    for m in TABLE_METRICS:
        b, t = base["aggregate"].get(m), trained["aggregate"].get(m)
        if (not b or b.get("mean") is None) and (not t or t.get("mean") is None):
            continue
        d = None
        if b and t and b.get("mean") is not None and t.get("mean") is not None:
            d = t["mean"] - b["mean"]
        deltas[m] = d
        rows.append((m, _fmt(b), _fmt(t), "n/a" if d is None else f"{d:+.4f}"))
    widths = [max(len(r[i]) for r in rows) for i in range(4)]
    lines = [" | ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows]
    lines.insert(1, "-+-".join("-" * w for w in widths))
    return "\n".join(lines), deltas


def comparison_mismatches(base: dict[str, Any], trained: dict[str, Any]) -> list[str]:
    """Fairness preconditions for a Base vs Trained comparison; every mismatch fails closed."""
    mismatches: list[str] = []
    for key in ("eval_sha256", "seeds", "backend", "harness_contract"):
        bv, tv = base.get(key), trained.get(key)
        if bv in (None, "") or tv in (None, "") or bv != tv:
            mismatches.append(f"{key}: base={bv} trained={tv}")
    bg = base.get("generation") or {}
    tg = trained.get("generation") or {}
    for key in ("max_turns", "temperature", "top_p", "max_new_tokens"):
        if key not in bg or key not in tg or bg.get(key) != tg.get(key):
            mismatches.append(f"generation.{key}: base={bg.get(key)} trained={tg.get(key)}")
    return mismatches


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m comicloc.eval.run_eval", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="HF id / local path / LoRA dir, or mock:base|mock:trained|mock:oracle")
    p.add_argument("--eval-file", required=True, help="JSONL path, hf://datasets/<repo>/<file>, or fresh:<seed>:<count>")
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--output", required=True, help="where to write the JSON report")
    p.add_argument("--backend", default="auto", choices=["auto", "hf", "vllm", "transformers", "openai_compat", "mock"])
    p.add_argument("--engine", default="auto", choices=["auto", "vllm", "transformers"], help="engine for --backend hf")
    p.add_argument("--base-url", default="http://localhost:8000/v1", help="openai_compat server")
    p.add_argument("--api-model", default=None, help="served model name for openai_compat (defaults to --model)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.8)
    p.add_argument("--max-new-tokens", type=int, default=1536)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS, help="model turns per scene (training default: 8)")
    p.add_argument("--tool-impl", default="auto", choices=["auto", "local", "env"])
    p.add_argument("--limit", type=int, default=None, help="evaluate only the first N scenes")
    p.add_argument("--sacrebleu", action="store_true", help="also report sacrebleu chrF++ if installed")
    p.add_argument("--enable-comet", action="store_true", help="also report local Unbabel/wmt22-comet-da if installed")
    p.add_argument("--no-samples", action="store_true", help="omit per-scene outputs from the report")
    p.add_argument("--compare-base", default=None, help="base report JSON to print a Base vs Trained delta table")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
    rows, _full_digest = load_scene_rows(args.eval_file)
    rows = rows[: args.limit]
    digest = rows_digest(rows)
    scenes = [ComicScene.from_dict(r) for r in rows]
    backend = make_backend(
        args.backend, args.model, base_url=args.base_url, api_model=args.api_model, engine=args.engine,
        temperature=args.temperature, top_p=args.top_p, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
    )
    print(f"[comicloc-eval] model={args.model} backend={backend.name} scenes={len(scenes)} seeds={seeds}", file=sys.stderr)
    result = evaluate(
        backend, scenes, seeds, max_turns=args.max_turns, tool_impl=args.tool_impl,
        use_sacrebleu=args.sacrebleu, enable_comet=args.enable_comet, keep_samples=not args.no_samples, log=sys.stderr,
    )
    report: dict[str, Any] = {
        "harness_version": HARNESS_VERSION,
        "model": args.model,
        "backend": backend_kind(backend),
        "backend_name": backend.name,
        "eval_file": args.eval_file,
        "eval_sha256": digest,
        "n_scenes": len(scenes),
        "seeds": seeds,
        "keyless": bool(getattr(backend, "keyless", False)),
        "composite_weights": COMPOSITE_WEIGHTS,
        "generation": {"temperature": args.temperature, "top_p": args.top_p, "max_new_tokens": args.max_new_tokens,
                       "max_turns": args.max_turns},
        **result,
    }
    if args.compare_base:
        with open(args.compare_base, encoding="utf-8") as f:
            base = json.load(f)
        mismatches = comparison_mismatches(base, report)
        if mismatches:
            print("[comicloc-eval] ERROR: refusing unfair Base vs Trained comparison:", file=sys.stderr)
            for mismatch in mismatches:
                print(f"  - {mismatch}", file=sys.stderr)
            return 2
        table, deltas = compare_table(base, report)
        report["comparison"] = {"base_report": args.compare_base, "base_model": base.get("model"), "delta": deltas}
        print(f"\nBase ({base.get('model')}) vs Trained ({args.model})\n{table}\n")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    agg = report["aggregate"]
    for m in TABLE_METRICS:
        if agg.get(m, {}).get("mean") is not None:
            print(f"{m:28s} {_fmt(agg[m])}")
    print(f"COMICLOC_SCORE={report['primary_mean']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
