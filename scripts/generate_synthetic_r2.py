#!/usr/bin/env python3
"""Round 2 synthetic episode generation: dense KR + CN + JA episodes via OpenAI + dual-model OpenRouter critic.

Reads OPENAI_API_KEY / OPENROUTER_API_KEY from the environment (source .env in the calling shell); never prints
them. Episodes are deterministic in (episode_id, seed), so shards can run in parallel and merge afterwards:

    for k in 0..N-1:  generate_synthetic_r2.py --shard $k --shards N --out data/synthetic_manhwa_r2_parts
    generate_synthetic_r2.py --merge data/synthetic_manhwa_r2_parts --out data/synthetic_manhwa_r2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from comicloc.data import synthetic_manhwa as syn

# Requested episodes per language (buffer above the ~16/12/12 kept target to absorb critic rejections).
R2_PLAN = {"ko": 28, "zh": 20, "ja": 20}
# Kept-episode cap per language when merging (matching the requested ~16 KR / 12 CN / 12 JA).
R2_KEPT_CAP = {"ko": 16, "zh": 12, "ja": 12}
R2_N_PAGES = 6
R2_BUBBLES = (6, 12)
R2_SFX = (0, 3)


def r2_requests() -> list[syn.EpisodeRequest]:
    """Dense 6-page episodes, genres cycled inside each language block, ids namespaced ``_r2_``."""
    reqs: list[syn.EpisodeRequest] = []
    for lang, n in R2_PLAN.items():
        for i in range(n):
            genre = syn.GENRES[i % len(syn.GENRES)]
            rels = syn._GENRE_RELS[genre]
            rng_i = int(hashlib.sha256(f"r2-rels|{lang}|{i}".encode()).hexdigest()[:8], 16)
            pair = (rels[rng_i % len(rels)], rels[(rng_i // len(rels)) % len(rels)])
            reqs.append(
                syn.EpisodeRequest(
                    episode_id=f"syn_{genre}_{lang}_r2_{i:04d}",
                    genre=genre,
                    source_lang=lang,
                    n_pages=R2_N_PAGES,
                    relationships=pair,
                    include_injection=(i % 2 == 0),
                    seed=2,
                    bubbles_per_page=R2_BUBBLES,
                    sfx_per_page=R2_SFX,
                    prompt_version=syn.PROMPT_VERSION_R2,
                )
            )
    return reqs


def _load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def merge(parts_dir: Path, out_dir: Path, kept_cap: dict[str, int] | None = None,
          drop_episodes: tuple[str, ...] = ()) -> dict[str, int]:
    """Concatenate shard split files, keep whole episodes, cap kept episodes per language."""
    all_rows: dict[str, dict] = {}
    for shard in sorted(parts_dir.glob("shard_*")):
        for split in syn.SPLITS:
            for row in _load_rows(shard / f"{split}.jsonl"):
                all_rows[row["scene_id"]] = row
    if drop_episodes:
        all_rows = {sid: r for sid, r in all_rows.items() if r["episode_id"] not in set(drop_episodes)}
    if kept_cap:
        # Keep the first `cap` episodes per language (plan order), whole episodes only.
        per_lang: dict[str, list[str]] = {}
        for row in all_rows.values():
            per_lang.setdefault(row["source_lang"], [])
            if row["episode_id"] not in per_lang[row["source_lang"]]:
                per_lang[row["source_lang"]].append(row["episode_id"])
        allowed = {
            ep
            for lang, eps in per_lang.items()
            for ep in sorted(eps)[: kept_cap.get(lang, len(eps))]
        }
        all_rows = {sid: r for sid, r in all_rows.items() if r["episode_id"] in allowed}
    scenes = [syn.ComicScene.from_dict(r) for r in all_rows.values()]
    counts = syn.write_splits(scenes, out_dir)
    episodes = sorted({r["episode_id"] for r in all_rows.values()})
    manifest = {
        "round": 2,
        "generator_model": os.environ.get("OPENAI_MODEL", syn.DEFAULT_OPENAI_MODEL),
        "prompt_version": syn.PROMPT_VERSION_R2,
        "n_pages": R2_N_PAGES,
        "bubbles_per_page": list(R2_BUBBLES),
        "episodes": episodes,
        "episode_count": len(episodes),
        "scene_counts": counts,
        "lang_counts": {l: sum(1 for r in all_rows.values() if r["source_lang"] == l) for l in R2_PLAN},
        "kept_cap": kept_cap,
        "dropped_episodes": list(drop_episodes),
    }
    (out_dir / "generation_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--merge", type=Path, help="merge shard parts dir instead of generating")
    ap.add_argument("--drop-episode", action="append", default=[],
                    help="exclude a whole episode from the merge (repeatable)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list-plan", action="store_true")
    ap.add_argument("--openai-model", default=os.environ.get("OPENAI_MODEL", syn.DEFAULT_OPENAI_MODEL))
    ap.add_argument("--critic-models", default="qwen/qwen3-235b-a22b-2507,google/gemini-2.5-flash-lite")
    ap.add_argument("--threshold", type=float, default=3.5)
    args = ap.parse_args(argv)

    if args.list_plan:
        reqs = r2_requests()
        print(json.dumps([r.episode_id for r in reqs], indent=0))
        return 0
    if args.out is None:
        ap.error("--out is required")
    if args.merge:
        m = merge(args.merge, args.out, R2_KEPT_CAP, tuple(args.drop_episode))
        print(json.dumps({"episodes": m["episode_count"], "scenes": m["scene_counts"], "langs": m["lang_counts"]}, indent=1))
        return 0

    reqs = r2_requests()[args.shard :: args.shards]
    if args.dry_run:
        generator, critic = syn.DryRunGenerator(), syn.HeuristicCritic(args.threshold)
        source, attribution = syn.NEBIUS_SOURCE, None
    else:
        if not os.environ.get("OPENAI_API_KEY"):
            print("OPENAI_API_KEY is not set", file=sys.stderr)
            return 2
        if not os.environ.get("OPENROUTER_API_KEY"):
            print("OPENROUTER_API_KEY is not set", file=sys.stderr)
            return 2
        generator = syn.OpenAIGenerator(syn.openai_client_from_env(), model=args.openai_model)
        critic = syn.OpenRouterCritic(
            syn.openrouter_client_from_env(), [m for m in args.critic_models.split(",") if m], args.threshold
        )
        source, attribution = syn.OPENAI_SOURCE, syn.OPENAI_SYNTHETIC_ATTRIBUTION
    scenes, report = syn.generate_episodes(
        reqs, generator, critic, dry_run=args.dry_run, source=source, attribution=attribution,
        val_frac=0.10, eval_frac=0.0,
    )
    out = args.out / f"shard_{args.shard}"
    counts = syn.write_splits(scenes, out)
    (out / "shard_report.json").write_text(
        json.dumps({"requested": report.requested, "generated": report.generated_scenes,
                    "kept": report.kept_scenes, "rejected": report.rejected}, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"shard": args.shard, "requested": report.requested, "generated": report.generated_scenes,
                      "kept": report.kept_scenes, "rejected": len(report.rejected), "splits": counts}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
