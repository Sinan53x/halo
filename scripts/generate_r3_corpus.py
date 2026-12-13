#!/usr/bin/env python3
"""Round 3 frontier corpus: gpt-4.1 episodes + 3-model OpenRouter critic ensemble, zero eval contamination.

Keys are read from .env inside this process (OPENAI_API_KEY, OPENROUTER_API_KEY) and never printed.
Every API response is cached under <out>/cache, so a rerun (e.g. with a larger --per-lang to top up a
language) only pays for calls that have not finished yet.

    uv run --offline python scripts/generate_r3_corpus.py --out data/synthetic_manhwa_r3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from comicloc.data import synthetic_r3 as r3

PROTECTED = {
    "eval": (ROOT / "data/built/comicloc-scenes/eval.jsonl", "f3249dc8"),
    "fresh_eval": (ROOT / "data/built/comicloc-scenes/fresh_eval.jsonl", "53b4ab08"),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "data/synthetic_manhwa_r3")
    ap.add_argument("--per-lang", type=int, default=50, help="episodes requested per language")
    ap.add_argument("--keep-per-lang", type=int, default=40)
    ap.add_argument("--langs", default="ko,zh,ja")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--critic-models", default=",".join(r3.CRITIC_MODELS))
    ap.add_argument("--max-openai-usd", type=float, default=25.0)
    ap.add_argument("--max-openrouter-usd", type=float, default=8.0)
    ap.add_argument("--env-file", type=Path, default=ROOT / ".env")
    ap.add_argument("--list-plan", action="store_true")
    args = ap.parse_args(argv)

    langs = tuple(x for x in args.langs.split(",") if x)
    if args.list_plan:
        print(json.dumps([r.__dict__ for r in r3.plan_requests(args.per_lang, langs=langs)], ensure_ascii=False,
                         indent=1, default=list))
        return 0
    r3.load_env_file(args.env_file, ("OPENAI_API_KEY", "OPENROUTER_API_KEY"))
    missing = [k for k in ("OPENAI_API_KEY", "OPENROUTER_API_KEY") if not os.environ.get(k)]
    if missing:
        print(f"missing environment keys: {missing}", file=sys.stderr)
        return 2
    protected = r3.load_protected({k: v[0] for k, v in PROTECTED.items()}, {k: v[1] for k, v in PROTECTED.items()})
    meta = {k: {"path": str(v[0].relative_to(ROOT)), "rows": len(protected[k]), "canonical_sha256_prefix": v[1],
                "hf": f"hf://datasets/Sinanxv/comicloc-scenes/{v[0].name}"} for k, v in PROTECTED.items()}
    gen = r3.HttpChatClient(os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1",
                            os.environ["OPENAI_API_KEY"])
    critic = r3.HttpChatClient("https://openrouter.ai/api/v1", os.environ["OPENROUTER_API_KEY"], timeout_s=180.0,
                               extra_headers={"X-Title": "ComicLoc-Agent R3 critic ensemble"})
    cfg = r3.CorpusConfig(out_dir=args.out, per_lang=args.per_lang, keep_per_lang=args.keep_per_lang, langs=langs,
                          workers=args.workers, critic_models=tuple(m for m in args.critic_models.split(",") if m),
                          max_openai_usd=args.max_openai_usd, max_openrouter_usd=args.max_openrouter_usd)
    manifest = r3.run_corpus(cfg, gen, critic, protected, protected_meta=meta)
    summary = {k: manifest[k] for k in ("episodes_requested", "episodes_kept", "episodes_rejected", "status_counts",
                                        "counts_by_lang", "spend_usd", "wall_clock_s")}
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
