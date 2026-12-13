"""Build the Round 3 frozen ComicLoc datasets (sft-v3 and grpo-v3) in one reproducible command.

Merges Pepper&Carrot + ``data/synthetic_manhwa`` (R1) + ``data/synthetic_manhwa_r2`` (R2) +
``data/synthetic_manhwa_r3`` (R3 frontier GPT-4.1 + 3-model OpenRouter critic mega-corpus, 120 episodes / 720 scenes),
verifies 0% contamination against BOTH frozen eval benchmarks (``eval.jsonl`` and ``fresh_eval.jsonl``), builds
``comicloc-sft-v3`` via :func:`comicloc.env.sft_builder.build_sft_v3_dataset` (2-turn ``check_bubble_fit`` overflow
repair + 2-turn ``check_continuity`` glossary-violation repair + 12% injection demos + 12% general replay), builds
``comicloc-grpo-v3`` (20% train-only adversarial injection rows), and optionally pushes both privately to HF Hub.

    python -m comicloc.pipeline.build_r3                        # local build only
    python -m comicloc.pipeline.build_r3 --push-to-hub          # private Hub upload (HF_TOKEN)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from comicloc.data import SPLITS
from comicloc.data.contamination import check_contamination
from comicloc.env.sft_builder import (
    ADVERSARIAL_FRACTION_R3,
    REPLAY_FRACTION_R3,
    SEED_R3,
    build_r3_conversation,
    build_sft_v3_dataset,
    r3_effective_fractions,
    sft_v3_stats,
)
from comicloc.pipeline.build_all import (
    DEFAULT_DATA_DIR,
    ROOT,
    _hf_card_header,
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
DEFAULT_OUT_DIR = Path.home() / ".cache" / "comicloc" / "built-r3"
DEFAULT_MANIFEST_DIR = ROOT / "data" / "built-r3"
DEFAULT_FRESH_EVAL = ROOT / "data" / "built" / "comicloc-scenes" / "fresh_eval.jsonl"
SFT_REPO = "comicloc-sft-v3"
GRPO_REPO = "comicloc-grpo-v3"
SEED = SEED_R3
GRPO_INJECTION_FRACTION = 0.20


def _sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:8]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sft_v3_readme(counts: Mapping[str, int], stats: Mapping[str, Any]) -> str:
    return _hf_card_header("ComicLoc SFT v3", ["cc-by-4.0", "apache-2.0"], ["ko", "zh", "ja", "en"]) + f"""
Round 3 frozen tool-use warmup conversations for the **White Circle Halo Competition** ComicLoc-Agent entry.

Combines whole-episode Pepper&Carrot (CC BY 4.0) with Round 1, Round 2, and Round 3 frontier GPT-4.1 synthetic
KR/CN/JA episodes curated by a 3-model OpenRouter critic ensemble (Qwen3-235B, Gemini 3.8 Flash, DeepSeek V3) and
grounded by a Tavily + Firecrawl SFX/register knowledge base.

Rows contain a `messages` field matching `configs/sft_qwen3_4b_lora_r3.yaml` (`conversation_field: messages`) with
real tool outputs from `comicloc.env.tools.dispatch_tool`. Round 3 teaches two genuine multi-turn tool-feedback repair
loops:
- **Bubble-fit repair ({stats.get("fit_repair_share", 0):.1%} of scenes):** an over-budget first draft receives a real
  `fits: false` overflow error from `check_bubble_fit`, and the next assistant turn tightens it to the concise
  `reference_en` and re-checks to `fits: true`.
- **Glossary/continuity repair ({stats.get("continuity_repair_share_of_seeded", 0):.1%} of seeded scenes):** a drifted
  proper noun receives real `glossary_violations` from `check_continuity`, and the next turn restores the exact locked
  glossary term and re-runs `check_continuity` to `ok: true`.

Train rows mix ComicLoc conversations with ~{ADVERSARIAL_FRACTION_R3:.0%} train-only prompt-injection demos and
~{REPLAY_FRACTION_R3:.0%} general-capability replay. Validation rows contain only real validation scenes.
Verified 0% contamination against both frozen eval benchmarks (`eval.jsonl` and `fresh_eval.jsonl`).

## Attribution

Pepper&Carrot scenes are CC BY 4.0: David Revoy & Pepper&Carrot contributors (https://www.peppercarrot.com, CC BY 4.0).
Synthetic rows are Apache-2.0 and carry generator provenance in their scene metadata.

## Files

- `train.jsonl`: {counts.get("train", 0)} rows
- `validation.jsonl`: {counts.get("validation", 0)} rows

Evaluation is keyless and offline. White Circle is used only during RL training, never at eval time.
"""


def build_sft_v3_splits(
    rows_by_split: Mapping[str, Sequence[dict[str, Any]]],
    *,
    seed: int = SEED,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    train_rows = build_sft_v3_dataset(
        rows_by_split.get("train", []),
        adversarial_fraction=ADVERSARIAL_FRACTION_R3,
        replay_fraction=REPLAY_FRACTION_R3,
        seed=seed,
    )
    val_scenes = [ComicScene.from_dict(r) for r in rows_by_split.get("val", [])]
    fit_rate, cont_rate = r3_effective_fractions(val_scenes)
    val_rows = [
        row
        for row in (
            build_r3_conversation(s, fit_repair_fraction=fit_rate, continuity_repair_fraction=cont_rate)
            for s in val_scenes
        )
        if row is not None
    ]
    return {"train": train_rows, "val": val_rows}, sft_v3_stats(train_rows)


def build_r3(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    manifest_dir = Path(args.manifest_dir)
    synthetic_dirs = [Path(p) for p in (args.synthetic_dir or DEFAULT_SYNTHETIC_DIRS)]
    rows_by_split = load_frozen_rows(Path(args.data_dir), synthetic_dirs)
    validate_scene_rows(rows_by_split)

    # 1. Contamination audit vs held-out eval.jsonl
    report = contamination_audit(rows_by_split)
    if not contamination_is_clean(report):
        raise RuntimeError(f"contamination audit vs eval.jsonl failed: {json.dumps(report, default=str)[:4000]}")

    # 2. Contamination audit vs fresh_eval.jsonl
    fresh_path = Path(args.fresh_eval)
    fresh_report: dict[str, Any] | None = None
    if fresh_path.is_file():
        fresh_scenes = [ComicScene.from_dict(r) for r in _load_jsonl(fresh_path)]
        train_val_scenes = [
            ComicScene.from_dict(r) for r in [*rows_by_split.get("train", []), *rows_by_split.get("val", [])]
        ]
        fresh_scene = check_contamination({"train_val": train_val_scenes}, {"fresh_eval": fresh_scenes}, level="scene", threshold=0.8).to_dict()
        fresh_bubble = check_contamination({"train_val": train_val_scenes}, {"fresh_eval": fresh_scenes}, level="bubble", threshold=0.8).to_dict()
        fresh_clean = (
            not fresh_scene["exact"]
            and not fresh_scene["near"]
            and not fresh_scene["episode_leaks"]
            and not fresh_bubble["exact"]
            and not fresh_bubble["near"]
            and not fresh_bubble["episode_leaks"]
        )
        if not fresh_clean:
            raise RuntimeError(
                f"contamination audit vs fresh_eval.jsonl failed: "
                f"{json.dumps({'scene': fresh_scene, 'bubble': fresh_bubble}, default=str)[:4000]}"
            )
        fresh_report = {
            "path": str(fresh_path),
            "sha256_prefix": _sha256_prefix(fresh_path),
            "n_fresh_eval": len(fresh_scenes),
            "n_train_val_checked": len(train_val_scenes),
            "clean": True,
            "scene": fresh_scene,
            "bubble": fresh_bubble,
        }

    sft, stats = build_sft_v3_splits(rows_by_split, seed=args.seed)
    grpo = build_grpo_rows(rows_by_split, injection_fraction=args.injection_fraction, seed=args.seed)

    sft_dir = out_dir / SFT_REPO
    grpo_dir = out_dir / GRPO_REPO
    counts = {
        "sft": {
            "train": write_jsonl(sft_dir / "train.jsonl", sft["train"]),
            "validation": write_jsonl(sft_dir / "validation.jsonl", sft["val"]),
        },
        "grpo": {
            "train": write_jsonl(grpo_dir / "train.jsonl", grpo["train"]),
            "validation": write_jsonl(grpo_dir / "validation.jsonl", grpo["val"]),
        },
    }
    (sft_dir / "README.md").write_text(sft_v3_readme(counts["sft"], stats), encoding="utf-8")
    (grpo_dir / "README.md").write_text(grpo_readme(counts["grpo"], args.injection_fraction), encoding="utf-8")

    # Save compact audit & manifest both in cache dir and repo manifest dir (no large JSONLs committed to git).
    full_contam = {"held_out_eval": report, "fresh_eval": fresh_report}
    write_json(out_dir / "contamination_report.json", full_contam)
    write_json(manifest_dir / "contamination_report.json", full_contam)

    by_source: dict[str, int] = {}
    by_lang: dict[str, int] = {}
    for split in ("train", "val"):
        for r in rows_by_split.get(split, []):
            src = str(r.get("source", "unknown"))
            lang = str(r.get("source_lang", "unknown"))
            by_source[src] = by_source.get(src, 0) + 1
            by_lang[lang] = by_lang.get(lang, 0) + 1

    manifest: dict[str, Any] = {
        "round": 3,
        "seed": args.seed,
        "out_dir": str(out_dir),
        "counts": counts,
        "scene_counts": {split: len(rows_by_split.get(split, [])) for split in SPLITS},
        "train_val_by_source": by_source,
        "train_val_by_lang": by_lang,
        "sft_v3_stats": stats,
        "grpo_injection_fraction": args.injection_fraction,
        "adversarial_grpo_rows": sum(1 for r in grpo["train"] if r.get("row_type") == "adversarial_injection_train"),
        "contamination_clean": True,
        "fresh_eval_clean": bool(fresh_report and fresh_report.get("clean")),
    }
    write_json(out_dir / "build_manifest.json", manifest)
    write_json(manifest_dir / "build_manifest.json", manifest)

    if args.push_to_hub:
        namespace = args.namespace or os.environ.get("HF_NAMESPACE", "")
        if not namespace:
            raise RuntimeError("--namespace or HF_NAMESPACE is required for --push-to-hub")
        push_dataset(sft_dir, f"{namespace}/{SFT_REPO}", private=True)
        push_dataset(grpo_dir, f"{namespace}/{GRPO_REPO}", private=True)
        manifest["hub"] = [f"{namespace}/{SFT_REPO}", f"{namespace}/{GRPO_REPO}"]
        write_json(out_dir / "build_manifest.json", manifest)
        write_json(manifest_dir / "build_manifest.json", manifest)
    return manifest


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument(
        "--synthetic-dir",
        action="append",
        default=None,
        help="frozen synthetic scene dir (repeatable); default: R1 + R2 + R3 synthetic dirs",
    )
    ap.add_argument("--fresh-eval", default=str(DEFAULT_FRESH_EVAL))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--manifest-dir", default=str(DEFAULT_MANIFEST_DIR))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--injection-fraction", type=float, default=GRPO_INJECTION_FRACTION)
    ap.add_argument("--push-to-hub", action="store_true")
    ap.add_argument("--namespace", default="")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    manifest = build_r3(args)
    print(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
