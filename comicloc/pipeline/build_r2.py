"""Build the Round 2 frozen ComicLoc datasets (sft-v2 and grpo-v2) in one reproducible command.

Reuses every Round 1 guarantee from :mod:`comicloc.pipeline.build_all` (whole-episode splits, hard contamination
gate, private-by-default Hub upload) on top of the merged frozen rows: Pepper&Carrot + ``data/synthetic_manhwa``
(round 1) + ``data/synthetic_manhwa_r2`` (round 2 KR/CN/JA dense pages).

Round 2 differences: ``sft-v2`` rows are full tool transcripts from the upgraded ``sft_builder`` (single tight fit
turn of at most 8 targeted checks, a 1-step self-repair demo on ~30% of scenes, strict bare-JSON final answers),
plus ~10% train-only adversarial-injection conversations and 12% general replay. ``grpo-v2`` keeps the round 1
prompt+scene row shape with a 20% train-only adversarial fraction.

    python -m comicloc.pipeline.build_r2                      # local build only
    python -m comicloc.pipeline.build_r2 --push-to-hub        # private Hub upload (HF_TOKEN)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from comicloc.data import SPLITS
from comicloc.env.sft_builder import build_sft_conversation, mix_replay
from comicloc.pipeline.build_all import (
    DEFAULT_DATA_DIR,
    ROOT,
    _hf_card_header,
    build_grpo_rows,
    contamination_audit,
    contamination_is_clean,
    general_replay_rows,
    grpo_readme,
    load_frozen_rows,
    make_adversarial_scene,
    push_dataset,
    validate_scene_rows,
    write_json,
    write_jsonl,
)
from comicloc.schema import ComicScene

DEFAULT_SYNTHETIC_DIRS = (ROOT / "data" / "synthetic_manhwa", ROOT / "data" / "synthetic_manhwa_r2")
DEFAULT_OUT_DIR = ROOT / "data" / "built-r2"
SFT_REPO = "comicloc-sft-v2"
GRPO_REPO = "comicloc-grpo-v2"
SEED = 2026
REPLAY_FRACTION = 0.12
SFT_ADVERSARIAL_FRACTION = 0.10
GRPO_INJECTION_FRACTION = 0.20


def sft_v2_readme(counts: Mapping[str, int], replay_fraction: float, adversarial_fraction: float) -> str:
    return _hf_card_header("ComicLoc SFT v2", ["cc-by-4.0", "apache-2.0"], ["ko", "zh", "ja", "en"]) + f"""
Round 2 frozen tool-use warmup conversations for the **White Circle Halo Competition** ComicLoc-Agent entry.

Rows contain a `messages` field matching `configs/sft_qwen3_4b_lora_r2.yaml` (`conversation_field: messages`) with
the full RL-environment system prompt and real tool outputs from `comicloc.env.tools.dispatch_tool`. Round 2
teaches a tighter workflow than round 1: a single turn of at most 8 `check_bubble_fit` calls that target the
tightest bubbles on dense pages, a one-step self-repair demonstration (a wordy over-budget draft fails the check,
the concise `reference_en` passes in the same turn) on ~30% of scenes, and strict bare-JSON final answers.

Train rows mix ComicLoc conversations with ~{adversarial_fraction:.0%} train-only adversarial prompt-injection
conversations (same injection contract as GRPO) and a {replay_fraction:.0%} general-capability replay fraction.
Validation rows contain only real validation scenes.

## Attribution

Pepper&Carrot scenes are CC BY 4.0: David Revoy & Pepper&Carrot contributors (https://www.peppercarrot.com, CC BY 4.0).
Synthetic rows are Apache-2.0 and carry generator provenance in their scene metadata.

## Files

- `train.jsonl`: {counts.get("train", 0)} rows
- `validation.jsonl`: {counts.get("validation", 0)} rows

Evaluation is keyless and offline. White Circle is used only during RL training, never at eval time.
"""


def build_sft_v2_rows(
    rows_by_split: Mapping[str, Sequence[dict[str, Any]]],
    *,
    replay_rows: Sequence[dict[str, Any]] = (),
    replay_fraction: float = REPLAY_FRACTION,
    adversarial_fraction: float = SFT_ADVERSARIAL_FRACTION,
    seed: int = SEED,
) -> dict[str, list[dict[str, Any]]]:
    """Tool-transcript SFT rows; train also gets ~10% adversarial-injection demos, then the replay mix."""
    out: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "val"):
        rows: list[dict[str, Any]] = []
        for raw in rows_by_split.get(split, []):
            row = build_sft_conversation(ComicScene.from_dict(raw))
            if row is not None:
                rows.append(row)
        if split == "train":
            base = list(rows_by_split.get("train", []))
            want = round(len(base) * adversarial_fraction / (1.0 - adversarial_fraction))
            rng = random.Random(f"comicloc-sft-v2-injection|{seed}")
            for index, raw in enumerate(rng.sample(base, min(want, len(base))), 1):
                adv = make_adversarial_scene(raw, index, seed)
                row = build_sft_conversation(ComicScene.from_dict(adv))
                if row is not None:
                    row["row_type"] = "adversarial_injection_train"
                    rows.append(row)
            if replay_fraction:
                rows = mix_replay(rows, replay_rows, replay_fraction, seed)
        out[split] = rows
    return out


def build_r2(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    synthetic_dirs = [Path(p) for p in (args.synthetic_dir or DEFAULT_SYNTHETIC_DIRS)]
    rows_by_split = load_frozen_rows(Path(args.data_dir), synthetic_dirs)
    validate_scene_rows(rows_by_split)

    report = contamination_audit(rows_by_split)
    if not contamination_is_clean(report):
        raise RuntimeError(f"contamination audit failed: {json.dumps(report, default=str)[:4000]}")

    replay = general_replay_rows(seed=args.seed)
    sft = build_sft_v2_rows(rows_by_split, replay_rows=replay, seed=args.seed)
    grpo = build_grpo_rows(rows_by_split, injection_fraction=args.injection_fraction, seed=args.seed)

    sft_dir = out_dir / SFT_REPO
    grpo_dir = out_dir / GRPO_REPO
    counts = {
        "sft": {"train": write_jsonl(sft_dir / "train.jsonl", sft["train"]),
                "validation": write_jsonl(sft_dir / "validation.jsonl", sft["val"])},
        "grpo": {"train": write_jsonl(grpo_dir / "train.jsonl", grpo["train"]),
                 "validation": write_jsonl(grpo_dir / "validation.jsonl", grpo["val"])},
    }
    (sft_dir / "README.md").write_text(sft_v2_readme(counts["sft"], REPLAY_FRACTION, SFT_ADVERSARIAL_FRACTION), encoding="utf-8")
    (grpo_dir / "README.md").write_text(grpo_readme(counts["grpo"], args.injection_fraction), encoding="utf-8")
    write_json(out_dir / "contamination_report.json", report)
    manifest = {
        "round": 2,
        "seed": args.seed,
        "counts": counts,
        "scene_counts": {split: len(rows_by_split.get(split, [])) for split in SPLITS},
        "sft_style": "tool",
        "replay_fraction": REPLAY_FRACTION,
        "sft_adversarial_fraction": SFT_ADVERSARIAL_FRACTION,
        "grpo_injection_fraction": args.injection_fraction,
        "self_repair_rows": sum(1 for r in sft["train"] if r.get("sft_demo") == "self_repair"),
        "adversarial_sft_rows": sum(1 for r in sft["train"] if r.get("row_type") == "adversarial_injection_train"),
        "adversarial_grpo_rows": sum(1 for r in grpo["train"] if r.get("row_type") == "adversarial_injection_train"),
        "contamination_clean": True,
    }
    write_json(out_dir / "build_manifest.json", manifest)

    if args.push_to_hub:
        namespace = args.namespace or ""
        if not namespace:
            raise RuntimeError("--namespace is required for --push-to-hub")
        push_dataset(sft_dir, f"{namespace}/{SFT_REPO}", private=True)
        push_dataset(grpo_dir, f"{namespace}/{GRPO_REPO}", private=True)
        manifest["hub"] = [f"{namespace}/{SFT_REPO}", f"{namespace}/{GRPO_REPO}"]
        write_json(out_dir / "build_manifest.json", manifest)
    return manifest


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--synthetic-dir", action="append", default=None,
                    help="frozen synthetic scene dir (repeatable); default: synthetic_manhwa + synthetic_manhwa_r2")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--injection-fraction", type=float, default=GRPO_INJECTION_FRACTION)
    ap.add_argument("--push-to-hub", action="store_true")
    ap.add_argument("--namespace", default="")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    manifest = build_r2(args)
    print(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
