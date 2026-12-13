#!/usr/bin/env python3
"""Build the Tavily + Firecrawl comic-localization knowledge base under ``data/knowledge/``.

Dry run (default) prints the plan and spends nothing::

    uv run python scripts/build_web_knowledge.py

Live run (Tavily discovery -> Firecrawl scrape -> offline distillation)::

    uv run python scripts/build_web_knowledge.py --execute

Re-distill from the on-disk cache without any network calls::

    uv run python scripts/build_web_knowledge.py --distill-only

Keys come from the environment or ``.env`` (``TAVILY_API_KEY``, ``FIRECRAWL_API_KEY``) and are never printed.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from comicloc.data import web_knowledge as wk

OUT_DIR = ROOT / "data" / "knowledge"
DEFAULT_CACHE = Path.home() / ".cache" / "comicloc" / "web_knowledge"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--execute", action="store_true", help="call Tavily + Firecrawl (spends credits)")
    ap.add_argument("--distill-only", action="store_true", help="rebuild outputs from cache, no network")
    ap.add_argument("--env-file", default=str(ROOT / ".env"))
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--max-pages", type=int, default=48, help="Firecrawl page budget (1 credit/page)")
    ap.add_argument("--max-results", type=int, default=8, help="Tavily results per query")
    ap.add_argument("--rediscover", action="store_true", help="ignore cached Tavily results")
    args = ap.parse_args(argv)

    cache, out = Path(args.cache_dir), Path(args.out_dir)
    disc_path = cache / "discovery.json"
    scrape_path = cache / "scrape_ledger.json"

    if not args.execute and not args.distill_only:
        print(json.dumps({
            "mode": "dry-run",
            "tavily_queries": [q.text for q in wk.QUERIES],
            "seed_urls": [u for u, _, _ in wk.SEED_URLS],
            "firecrawl_page_budget": args.max_pages,
            "outputs": [str(out / "sfx_and_register_lexicon.json"), str(out / "crawl_report.json")],
        }, ensure_ascii=False, indent=1))
        return 0

    usage: dict[str, object] = {}
    if args.execute:
        tkey = wk.get_key("TAVILY_API_KEY", args.env_file)
        fkey = wk.get_key("FIRECRAWL_API_KEY", args.env_file)
        if not tkey or not fkey:
            print("missing TAVILY_API_KEY or FIRECRAWL_API_KEY", file=sys.stderr)
            return 2
        cache.mkdir(parents=True, exist_ok=True)
        prior = json.loads((cache / "usage.json").read_text(encoding="utf-8")) if (cache / "usage.json").exists() else {}
        usage["tavily_before"] = wk.tavily_usage(tkey)
        usage["firecrawl_remaining_before"] = wk.firecrawl_remaining(fkey)
        # Keep the first-ever balance so the report shows cumulative spend across re-runs.
        usage["firecrawl_remaining_initial"] = prior.get("firecrawl_remaining_initial",
                                                         prior.get("firecrawl_remaining_before",
                                                                   usage["firecrawl_remaining_before"]))

        if disc_path.exists() and not args.rediscover:
            disc = json.loads(disc_path.read_text(encoding="utf-8"))
            ledger, cands = disc["ledger"], [wk.Candidate(**c) for c in disc["candidates"]]
            print(f"[discover] reusing cached Tavily results ({len(ledger)} queries)")
        else:
            ledger, cands = wk.discover(wk.QUERIES, tkey, max_results=args.max_results)
            disc_path.write_text(json.dumps({"ledger": ledger, "candidates": [asdict(c) for c in cands]},
                                            ensure_ascii=False, indent=1), encoding="utf-8")
            ok = sum(1 for r in ledger if r["status"] == "ok")
            print(f"[discover] {ok}/{len(ledger)} Tavily queries ok, {len(cands)} candidate URLs")

        chosen = wk.select_urls(cands, limit=args.max_pages)
        print(f"[scrape] {len(chosen)} URLs selected")
        records = wk.scrape(chosen, fkey, cache / "pages")
        scrape_path.write_text(json.dumps([asdict(r) for r in records], ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[scrape] ok={sum(r.status == 'ok' for r in records)} error={sum(r.status == 'error' for r in records)}")
        usage["tavily_after"] = wk.tavily_usage(tkey)
        usage["firecrawl_remaining_after"] = wk.firecrawl_remaining(fkey)
        (cache / "usage.json").write_text(json.dumps(usage, indent=1), encoding="utf-8")
    else:
        if not disc_path.exists() or not scrape_path.exists():
            print("no cache; run with --execute first", file=sys.stderr)
            return 2
        ledger = json.loads(disc_path.read_text(encoding="utf-8"))["ledger"]
        records = [wk.ScrapeRecord(**r) for r in json.loads(scrape_path.read_text(encoding="utf-8"))]
        if (cache / "usage.json").exists():
            usage = json.loads((cache / "usage.json").read_text(encoding="utf-8"))

    live = {r.url for r in records}
    usage["superseded_scrapes"] = sorted(
        u for f in (cache / "pages").glob("*.json") if (u := json.loads(f.read_text(encoding="utf-8"))["url"]) not in live)
    wk.archive_open_pages(records, cache / "pages", out / "archive")
    pages = {r.url: wk.load_cached_markdown(cache / "pages", r.url) for r in records if r.status == "ok"}
    kb = wk.distill(pages, records)
    report = wk.build_report(ledger, records, usage, kb)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sfx_and_register_lexicon.json").write_text(json.dumps(kb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "crawl_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=1))
    problems = wk.validate_knowledge(kb)
    if problems:
        print("validation problems:\n  " + "\n  ".join(problems[:20]), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
