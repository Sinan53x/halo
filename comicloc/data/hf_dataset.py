"""Pack frozen train/val/eval JSONL and generate a Hugging Face dataset card.

The card carries full CC BY 4.0 attribution for David Revoy / Pepper&Carrot
(license link, upstream source, per-language translator credits, list of
changes made), split statistics, and the explicit "White Circle Halo Competition"
disclosure. Synthetic rows (Apache-2.0) are packed as a separate config.

CLI::

    python -m comicloc.data.hf_dataset --data data/peppercarrot [--synthetic data/synthetic] \
        [--out data/peppercarrot] [--repo-id user/comicloc-peppercarrot] [--push]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from comicloc.data import PEPPERCARROT_ATTRIBUTION, SPLITS
from comicloc.data.contamination import audit_rows, check_contamination, load_split_dir
from comicloc.schema import ComicScene

HF_SPLIT_NAME = {"train": "train", "val": "validation", "eval": "test"}


def compute_stats(rows_by_split: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    stats: dict[str, Any] = {"splits": {}, "totals": Counter()}
    for split in SPLITS:
        rows = rows_by_split.get(split, [])
        by_lang: dict[str, Counter[str]] = defaultdict(Counter)
        for r in rows:
            c = by_lang[r["source_lang"]]
            c["scenes"] += 1
            c["bubbles"] += len(r["bubbles"])
            c["sfx"] += len(r["sfx"])
            c["injection_scenes"] += int(bool(r.get("is_injection_test")))
        stats["splits"][split] = {
            "episodes": sorted({r["episode_id"] for r in rows}),
            "by_lang": {k: dict(v) for k, v in sorted(by_lang.items())},
            "scenes": len(rows),
            "bubbles": sum(len(r["bubbles"]) for r in rows),
            "sfx": sum(len(r["sfx"]) for r in rows),
        }
        for key in ("scenes", "bubbles", "sfx"):
            stats["totals"][key] += stats["splits"][split][key]
    stats["totals"] = dict(stats["totals"])
    return stats


def translator_credits(rows_by_split: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, list[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for rows in rows_by_split.values():
        for r in rows:
            extra = r.get("extra") or {}
            for name in extra.get("translators", []):
                out[r["source_lang"]].add(name)
    return {k: sorted(v) for k, v in sorted(out.items())}


def _stats_table(stats: Mapping[str, Any]) -> str:
    lines = ["| split | episodes | lang | scenes | bubbles | SFX |", "|---|---|---|---:|---:|---:|"]
    for split in SPLITS:
        s = stats["splits"][split]
        for lang, c in s["by_lang"].items():
            lines.append(f"| {HF_SPLIT_NAME[split]} | {len(s['episodes'])} | {lang} | {c['scenes']} | {c['bubbles']} | {c['sfx']} |")
    t = stats["totals"]
    lines.append(f"| **total** | | | **{t.get('scenes', 0)}** | **{t.get('bubbles', 0)}** | **{t.get('sfx', 0)}** |")
    return "\n".join(lines)


def render_card(
    stats: Mapping[str, Any],
    *,
    repo_id: str = "comicloc/comicloc-peppercarrot",
    credits: Mapping[str, Sequence[str]] | None = None,
    synthetic_stats: Mapping[str, Any] | None = None,
    contamination: Mapping[str, Any] | None = None,
) -> str:
    licenses = ["cc-by-4.0"] + (["apache-2.0"] if synthetic_stats else [])
    langs = sorted({lang for s in stats["splits"].values() for lang in s["by_lang"]} | {"en"})
    yaml = ["---", "license:"] + [f"- {lic}" for lic in licenses]
    yaml += ["language:"] + [f"- {lang}" for lang in langs]
    yaml += ["task_categories:", "- translation", "- text-generation",
             "pretty_name: ComicLoc-Agent Pepper&Carrot localization set",
             "size_categories:", "- 1K<n<10K" if stats["totals"].get("bubbles", 0) >= 1000 else "- n<1K",
             "tags:", "- comics", "- localization", "- manhwa", "- honorifics", "- sound-effects", "- halo",
             "configs:", "- config_name: default", "  data_files:"]
    for split in SPLITS:
        yaml += [f"  - split: {HF_SPLIT_NAME[split]}", f"    path: {split}.jsonl"]
    if synthetic_stats:
        yaml += ["- config_name: synthetic", "  data_files:"]
        for split in SPLITS:
            yaml += [f"  - split: {HF_SPLIT_NAME[split]}", f"    path: synthetic/{split}.jsonl"]
    yaml.append("---")

    credit_lines = "\n".join(f"- **{lang}**: {', '.join(names)}" for lang, names in (credits or {}).items()) or "- see `extra.translators` per row"
    eval_eps = ", ".join(stats["splits"]["eval"]["episodes"])
    val_eps = ", ".join(stats["splits"]["val"]["episodes"])
    body = f"""
# ComicLoc-Agent · Pepper&Carrot localization set

Page-level comic localization scenes (Korean / Chinese / Japanese → English) extracted from the
official multilingual lettering of **[Pepper&Carrot](https://www.peppercarrot.com)** by **David Revoy**.
Each row is one comic page in one source language, with speech bubbles and sound effects (SFX),
English reference lettering, reading order, bounding boxes, a character budget per bubble, speakers,
Korean honorific labels and a glossary seed. Used to train and evaluate the ComicLoc-Agent
(`Qwen/Qwen3-4B-Instruct-2507`) localization agent.

## Attribution (CC BY 4.0)

- **Original work:** *Pepper&Carrot* webcomic — art & scenario by **David Revoy**, with the Pepper&Carrot
  community of writers, beta-readers and translators. <https://www.peppercarrot.com>
- **Attribution string:** {PEPPERCARROT_ATTRIBUTION}
- **License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- **Source files:** <https://www.peppercarrot.com/0_sources/> (mirror of <https://framagit.org/peppercarrot/webcomics>)
- **Per-language translators / proofreaders (from each episode's `lang/<lang>/info.json`):**
{credit_lines}

Every row repeats `license`, `attribution`, and the exact source SVG / text-free artwork URLs in `extra`.

### Changes made
- Extracted bubble and SFX text from the official per-language Inkscape SVG files (artwork untouched).
- Aligned KO/ZH/JA text objects to the official English lettering by SVG element id, then by position.
- Took speakers and reading order from the official English transcripts; derived `char_budget` from text-frame geometry and English length.
- Added heuristic Korean honorific labels (`banmal`/`haeyo`/`hapsyo`/`neutral`) and glossary seeds from the official names-reference `.po` files.
- Removed titles, credits and the recurring patron-support page (boilerplate that would leak across splits).

## Splits (whole-episode, zero leakage)

Episodes are never split across train/validation/test. Test (`eval.jsonl`) holds out 5 Korean-aligned
episodes plus 2 episodes that exist only in Chinese/Japanese (generalization probe); validation holds out 3 more.

- validation episodes: {val_eps}
- test episodes: {eval_eps}

{_stats_table(stats)}
"""
    if synthetic_stats:
        body += f"""
## Synthetic config (Apache-2.0)

`synthetic/` contains Korean/Chinese manhwa-style episodes generated with Nebius Token Factory and filtered by an
OpenRouter multi-model critic (rows carry `source="nebius_synthetic"`, `generator_model`, `generation_prompt_version`).
They are original synthetic text released under Apache-2.0 and are not derived from Pepper&Carrot.

{_stats_table(synthetic_stats)}
"""
    if contamination:
        body += f"""
## Contamination check

Exact (normalized-hash) and near-duplicate (char 3-gram MinHash, Jaccard ≥ 0.8) checks of train vs validation/test:
scene-level exact={contamination.get('scene_exact', '?')}, near={contamination.get('scene_near', '?')};
bubble-level exact={contamination.get('bubble_exact', '?')}, near={contamination.get('bubble_near', '?')};
english-reference exact={contamination.get('scene_english_exact', '?')}, near={contamination.get('scene_english_near', '?')};
english-reference bubble exact={contamination.get('bubble_english_exact', '?')}, near={contamination.get('bubble_english_near', '?')};
episode leaks={contamination.get('episode_leaks', '?')}. Metadata audit of 100 rows: {contamination.get('audit', '?')}.
"""
    body += f"""
## Schema

See `comicloc/schema.py::ComicScene`. Key fields: `scene_id`, `episode_id`, `page_num`, `source_lang`, `target_lang`,
`source`, `license`, `attribution`, `split`, `bubbles[{{id, order, kind, speaker, honorific_level, text_src, bbox, char_budget, reference_en}}]`,
`sfx[{{id, order, text_src, bbox, char_budget, reference_en}}]`, `glossary_seed`, `characters`, `extra`.
`bbox` is `[x, y, w, h]` in page pixels of the 2481×3503 source page.

## Disclosure

White Circle Halo Competition disclosure: this dataset was built for ComicLoc-Agent, an entry in the
**White Circle Halo Competition**. Trained with White Circle Halo. Models trained on this dataset were fine-tuned
with the Halo framework; the dataset itself is frozen and evaluation runs offline without API keys.

## Citation / reuse

If you reuse this dataset you must keep the CC BY 4.0 attribution to David Revoy and the Pepper&Carrot contributors
(`{repo_id}`).
"""
    return "\n".join(yaml) + "\n" + body.lstrip("\n")


def pack(
    data_dir: str | Path,
    *,
    out_dir: str | Path | None = None,
    synthetic_dir: str | Path | None = None,
    repo_id: str = "comicloc/comicloc-peppercarrot",
) -> Path:
    """Validate rows, copy JSONL into ``out_dir`` (if different) and write ``README.md``."""
    data_dir = Path(data_dir)
    out = Path(out_dir) if out_dir else data_dir
    out.mkdir(parents=True, exist_ok=True)
    rows = load_split_dir(data_dir)
    for split in SPLITS:
        if split not in rows:
            raise FileNotFoundError(f"{data_dir}/{split}.jsonl missing")
        for r in rows[split]:
            ComicScene.from_dict(r)  # schema check
            if r["split"] != split:
                raise ValueError(f"{r['scene_id']} is in {split}.jsonl but has split={r['split']}")
        if out.resolve() != data_dir.resolve():
            shutil.copyfile(data_dir / f"{split}.jsonl", out / f"{split}.jsonl")
    syn_stats = None
    if synthetic_dir:
        syn_rows = load_split_dir(synthetic_dir)
        syn_stats = compute_stats(syn_rows)
        (out / "synthetic").mkdir(exist_ok=True)
        for split in SPLITS:
            shutil.copyfile(Path(synthetic_dir) / f"{split}.jsonl", out / "synthetic" / f"{split}.jsonl")
    scenes = {k: [ComicScene.from_dict(r) for r in v] for k, v in rows.items()}
    prot = {k: v for k, v in scenes.items() if k != "train"}
    sc = check_contamination({"train": scenes["train"]}, prot, level="scene")
    bc = check_contamination({"train": scenes["train"]}, prot, level="bubble")
    audit = audit_rows([r for v in rows.values() for r in v], sample_size=100)
    contamination = {"scene_exact": len(sc.exact), "scene_near": len(sc.near), "bubble_exact": len(bc.exact),
                     "bubble_near": len(bc.near), "scene_english_exact": len(sc.english_exact),
                     "scene_english_near": len(sc.english_near), "bubble_english_exact": len(bc.english_exact),
                     "bubble_english_near": len(bc.english_near), "episode_leaks": len(sc.episode_leaks),
                     "audit": "pass" if audit.ok else f"FAIL ({len(audit.errors)} errors)"}
    card = render_card(compute_stats(rows), repo_id=repo_id, credits=translator_credits(rows),
                       synthetic_stats=syn_stats, contamination=contamination)
    (out / "README.md").write_text(card, encoding="utf-8")
    return out


def push_to_hub(folder: str | Path, repo_id: str, *, private: bool = True) -> None:
    """Upload ``folder`` to a HF dataset repo; private by default during development."""
    try:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("pip install huggingface_hub to push") from exc
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not set")
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True, private=private)
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="dataset")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pack frozen JSONL + HF dataset card")
    ap.add_argument("--data", default="data/peppercarrot")
    ap.add_argument("--synthetic", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--repo-id", default="comicloc/comicloc-peppercarrot")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--public", action="store_true", help="make a pushed repository public (final release opt-in)")
    args = ap.parse_args(argv)
    out = pack(args.data, out_dir=args.out, synthetic_dir=args.synthetic, repo_id=args.repo_id)
    print(json.dumps({"out": str(out), "card": str(out / "README.md")}))
    if args.push:
        push_to_hub(out, args.repo_id, private=not args.public)
    return 0


if __name__ == "__main__":
    sys.exit(main())
