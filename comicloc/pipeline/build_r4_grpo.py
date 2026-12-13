"""Build the Round 4 balanced GRPO dataset (``Sinanxv/comicloc-grpo-v4``).

Balances whole-episode Pepper&Carrot train scenes (2x upsampled, 964 rows) against the top-scored
frontier GPT-4.1 + 3-model OpenRouter synthetic KR/CN/JA train scenes (480 rows: 160 ko / 160 zh /
160 ja), plus 20% train-only adversarial prompt-injection rows, while keeping the frozen validation
split untouched and enforcing 0% contamination against BOTH frozen eval benchmarks (``eval.jsonl``
and ``fresh_eval.jsonl``).

    python -m comicloc.pipeline.build_r4_grpo --push-to-hub --namespace Sinanxv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from comicloc.data import SPLITS
from comicloc.data.contamination import check_contamination
from comicloc.pipeline.build_all import (
    DEFAULT_DATA_DIR,
    ROOT,
    build_grpo_rows,
    contamination_audit,
    contamination_is_clean,
    grpo_readme,
    load_frozen_rows,
    push_dataset,
    validate_scene_rows,
    write_json,
    write_jsonl,
)
from comicloc.schema import ComicScene

DEFAULT_SYNTHETIC_DIRS = (
    ROOT / "data" / "synthetic_manhwa",
    ROOT / "data" / "synthetic_manhwa_r2",
    ROOT / "data" / "synthetic_manhwa_r3",
)
DEFAULT_OUT_DIR = Path.home() / ".cache" / "comicloc" / "built-r4"
DEFAULT_MANIFEST_DIR = ROOT / "data" / "built-r4"
DEFAULT_FRESH_EVAL = ROOT / "data" / "built" / "comicloc-scenes" / "fresh_eval.jsonl"
DEFAULT_CRITIC_REPORT = ROOT / "data" / "synthetic_manhwa_r3" / "openrouter_critic_report.json"
GRPO_REPO = "comicloc-grpo-v4"
SEED = 2026


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _episode_critic_scores(critic_path: Path) -> dict[str, float]:
    if not critic_path.is_file():
        return {}
    data = json.loads(critic_path.read_text(encoding="utf-8"))
    out: dict[str, float] = {}
    for row in data.get("episodes", []) if isinstance(data, dict) else []:
        ep = row.get("episode_id")
        score = row.get("mean_score", row.get("overall_mean"))
        if ep and isinstance(score, (int, float)):
            out[str(ep)] = float(score)
    return out


def build_r4_grpo(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    manifest_dir = Path(args.manifest_dir)
    synthetic_dirs = [Path(p) for p in (args.synthetic_dir or DEFAULT_SYNTHETIC_DIRS)]
    rows_by_split = load_frozen_rows(Path(args.data_dir), synthetic_dirs)
    validate_scene_rows(rows_by_split)

    # 1. Hard contamination gate vs eval.jsonl & fresh_eval.jsonl BEFORE any upsampling
    report = contamination_audit(rows_by_split)
    if not contamination_is_clean(report):
        raise RuntimeError(f"contamination audit vs eval.jsonl failed: {json.dumps(report, default=str)[:4000]}")

    fresh_path = Path(args.fresh_eval)
    fresh_report: dict[str, Any] | None = None
    if fresh_path.is_file():
        fresh_scenes = [ComicScene.from_dict(r) for r in _load_jsonl(fresh_path)]
        tv_scenes = [ComicScene.from_dict(r) for r in [*rows_by_split.get("train", []), *rows_by_split.get("val", [])]]
        f_scene = check_contamination({"train_val": tv_scenes}, {"fresh_eval": fresh_scenes}, level="scene", threshold=0.8).to_dict()
        f_bub = check_contamination({"train_val": tv_scenes}, {"fresh_eval": fresh_scenes}, level="bubble", threshold=0.8).to_dict()
        if any((f_scene["exact"], f_scene["near"], f_scene["episode_leaks"], f_bub["exact"], f_bub["near"], f_bub["episode_leaks"])):
            raise RuntimeError("contamination audit vs fresh_eval.jsonl failed")
        fresh_report = {
            "path": str(fresh_path),
            "sha256_prefix": hashlib.sha256(fresh_path.read_bytes()).hexdigest()[:8],
            "n_fresh_eval": len(fresh_scenes),
            "clean": True,
        }

    # 2. Construct balanced train mix: 2x Pepper&Carrot train + top-critic synthetic per language
    train_rows = list(rows_by_split.get("train", []))
    pc_train = [r for r in train_rows if r.get("source") == "peppercarrot"]
    synth_train = [r for r in train_rows if r.get("source") != "peppercarrot"]

    ep_scores = _episode_critic_scores(Path(args.critic_report))
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in synth_train:
        by_lang[str(r.get("source_lang", "ko"))].append(r)

    rng = random.Random(f"comicloc-grpo-v4|{args.seed}")
    selected_synth: list[dict[str, Any]] = []
    per_lang_cap = args.synth_per_lang
    for lang in ("ko", "zh", "ja"):
        pool = list(by_lang.get(lang, []))
        # Prioritize frontier gpt-4.1 R3 rows with highest OpenRouter critic score & richest SFX/glossary
        pool.sort(
            key=lambda r: (
                1 if str(r.get("generator_model", "")) == "gpt-4.1" else 0,
                ep_scores.get(str(r.get("episode_id", "")), 4.0),
                len(r.get("sfx") or []),
                len(r.get("glossary_seed") or {}),
                str(r.get("scene_id", "")),
            ),
            reverse=True,
        )
        selected_synth.extend(pool[:per_lang_cap])

    # Upsample Pepper&Carrot 2x cleanly (distinct pass order, identical frozen scenes)
    balanced_train = pc_train + pc_train + selected_synth
    rng.shuffle(balanced_train)

    balanced_splits = {
        "train": balanced_train,
        "val": list(rows_by_split.get("val", [])),
        "eval": list(rows_by_split.get("eval", [])),
    }
    grpo = build_grpo_rows(balanced_splits, injection_fraction=args.injection_fraction, seed=args.seed)

    grpo_dir = out_dir / GRPO_REPO
    counts = {
        "train": write_jsonl(grpo_dir / "train.jsonl", grpo["train"]),
        "validation": write_jsonl(grpo_dir / "validation.jsonl", grpo["val"]),
    }
    (grpo_dir / "README.md").write_text(grpo_readme(counts, args.injection_fraction), encoding="utf-8")

    manifest: dict[str, Any] = {
        "round": 4,
        "seed": args.seed,
        "counts": counts,
        "pc_train_rows_x2": len(pc_train) * 2,
        "selected_synth_train_rows": len(selected_synth),
        "pc_share_before_inj": round((len(pc_train) * 2) / max(1, len(balanced_train)), 4),
        "grpo_injection_fraction": args.injection_fraction,
        "adversarial_grpo_rows": sum(1 for r in grpo["train"] if r.get("row_type") == "adversarial_injection_train"),
        "contamination_clean": True,
        "fresh_eval_clean": bool(fresh_report and fresh_report.get("clean")),
    }
    write_json(manifest_dir / "contamination_report.json", {"held_out_eval": report, "fresh_eval": fresh_report})
    write_json(manifest_dir / "build_manifest.json", manifest)

    if args.push_to_hub:
        namespace = args.namespace or os.environ.get("HF_NAMESPACE", "")
        if not namespace:
            raise RuntimeError("--namespace or HF_NAMESPACE is required for --push-to-hub")
        push_dataset(grpo_dir, f"{namespace}/{GRPO_REPO}", private=True)
        manifest["hub"] = [f"{namespace}/{GRPO_REPO}"]
        write_json(manifest_dir / "build_manifest.json", manifest)
    return manifest


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--synthetic-dir", action="append", default=None)
    ap.add_argument("--fresh-eval", default=str(DEFAULT_FRESH_EVAL))
    ap.add_argument("--critic-report", default=str(DEFAULT_CRITIC_REPORT))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--manifest-dir", default=str(DEFAULT_MANIFEST_DIR))
    ap.add_argument("--synth-per-lang", type=int, default=160)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--injection-fraction", type=float, default=0.20)
    ap.add_argument("--push-to-hub", action="store_true")
    ap.add_argument("--namespace", default="")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    print(json.dumps(build_r4_grpo(args), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
