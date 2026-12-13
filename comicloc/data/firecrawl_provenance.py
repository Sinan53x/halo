"""License-first provenance collector (Firecrawl optional) -> ``data/provenance.json``.

A page is archived only if its fetched content contains an allowed open-license
marker (license-first). Three modes, chosen automatically unless forced:

- ``firecrawl``: ``FIRECRAWL_API_KEY`` set -> Firecrawl ``/v1/scrape`` (markdown).
- ``direct``:    plain stdlib HTTP GET of the same allow-listed URLs.
- ``offline``:   no network; writes the static, hand-verified records below.

Safety limits: an explicit URL allow-list (no crawling beyond it), at most
``max_pages`` requests, ``min_interval_s`` between requests, 1 MB per page.

CLI::

    python -m comicloc.data.firecrawl_provenance --out data/provenance.json [--mode direct]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from comicloc.data import PEPPERCARROT_ATTRIBUTION

FIRECRAWL_URL = "https://api.firecrawl.dev/v1/scrape"
MAX_BYTES = 1_000_000

ALLOWED_LICENSE_MARKERS: dict[str, re.Pattern[str]] = {
    "CC-BY-4.0": re.compile(r"Creative Commons Attribution 4\.0|CC[- ]BY[- ]4\.0|creativecommons\.org/licenses/by/4\.0", re.I),
    "CC-BY-SA-4.0": re.compile(r"Attribution[- ]Share[- ]?Alike 4\.0|CC[- ]BY[- ]SA[- ]4\.0", re.I),
    "Apache-2.0": re.compile(r"Apache License,? Version 2\.0|Apache-2\.0", re.I),
}


@dataclass(frozen=True)
class Target:
    url: str
    kind: str  # license | upstream | glossary | credits
    expected_license: str
    note: str


TARGETS: tuple[Target, ...] = (
    Target("https://www.peppercarrot.com/0_sources/README.md", "upstream", "CC-BY-4.0",
           "Webcomics source repository README: content licensed CC BY 4.0."),
    Target("https://www.peppercarrot.com/en/license/index.html", "license", "CC-BY-4.0",
           "Pepper&Carrot license / credits page (redirects to about#credits)."),
    Target("https://creativecommons.org/licenses/by/4.0/legalcode.en", "license", "CC-BY-4.0",
           "CC BY 4.0 legal code."),
    Target("https://www.peppercarrot.com/0_sources/1_translation-names-references/kr.po", "glossary", "CC-BY-4.0",
           "Korean character/place-name glossary (translation names references)."),
    Target("https://www.peppercarrot.com/0_sources/1_translation-names-references/cn.po", "glossary", "CC-BY-4.0",
           "Chinese character/place-name glossary."),
    Target("https://www.peppercarrot.com/0_sources/1_translation-names-references/ja.po", "glossary", "CC-BY-4.0",
           "Japanese character/place-name glossary."),
)

# Glossary .po files carry no license string of their own; they inherit the repository license.
INHERITS_REPO_LICENSE = {"glossary"}


@dataclass
class ProvenanceRecord:
    url: str
    kind: str
    license: str
    note: str
    mode: str
    status: str  # archived | rejected_no_license | error | static
    license_evidence: str | None = None
    sha256: str | None = None
    bytes: int | None = None
    retrieved: str | None = None


@dataclass
class ProvenanceDoc:
    dataset: str = "ComicLoc-Agent Pepper&Carrot localization set"
    attribution: str = PEPPERCARROT_ATTRIBUTION
    license: str = "CC-BY-4.0"
    license_url: str = "https://creativecommons.org/licenses/by/4.0/"
    upstream: str = "https://framagit.org/peppercarrot/webcomics"
    changes_made: list[str] = field(default_factory=lambda: [
        "Extracted speech-bubble/SFX text from official per-language Inkscape SVGs (no artwork modified).",
        "Aligned KO/ZH/JA text objects to the official English lettering by SVG id and position.",
        "Derived char_budget, reading order, speaker and Korean honorific labels; added glossary seeds from names-reference .po files.",
        "Dropped title/credits/patron-support boilerplate; split by whole episode.",
    ])
    records: list[ProvenanceRecord] = field(default_factory=list)


def _evidence(text: str, expected: str) -> str | None:
    pat = ALLOWED_LICENSE_MARKERS.get(expected)
    m = pat.search(text) if pat else None
    if not m:
        return None
    s, e = max(0, m.start() - 60), min(len(text), m.end() + 60)
    return re.sub(r"\s+", " ", text[s:e]).strip()


def fetch_direct(url: str, timeout_s: float = 30.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "comicloc-agent-provenance/0.1"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read(MAX_BYTES).decode("utf-8", errors="replace")


def fetch_firecrawl(url: str, api_key: str, timeout_s: float = 60.0) -> str:
    body = json.dumps({"url": url, "formats": ["markdown"], "onlyMainContent": False}).encode()
    req = urllib.request.Request(FIRECRAWL_URL, data=body, method="POST",
                                 headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read(MAX_BYTES * 2).decode())
    if not data.get("success"):
        raise RuntimeError(f"firecrawl error: {data.get('error')}")
    return str(data.get("data", {}).get("markdown", ""))[:MAX_BYTES]


def collect(
    targets: Sequence[Target] = TARGETS,
    *,
    mode: str = "auto",
    max_pages: int = 10,
    min_interval_s: float = 1.0,
    fetch: Callable[[str], str] | None = None,
    today: str | None = None,
) -> ProvenanceDoc:
    """Fetch allow-listed targets and keep only license-verified records."""
    key = os.environ.get("FIRECRAWL_API_KEY", "")
    if mode == "auto":
        mode = "firecrawl" if key else "direct"
    if mode == "firecrawl" and not key:
        raise ValueError("FIRECRAWL_API_KEY not set")
    doc = ProvenanceDoc()
    stamp = today or time.strftime("%Y-%m-%d", time.gmtime())
    if mode == "offline":
        doc.records = [ProvenanceRecord(t.url, t.kind, t.expected_license, t.note, "offline", "static") for t in targets]
        return doc
    getter = fetch or ((lambda u: fetch_firecrawl(u, key)) if mode == "firecrawl" else fetch_direct)
    last = 0.0
    for i, t in enumerate(targets):
        if i >= max_pages:
            break
        wait = min_interval_s - (time.monotonic() - last)
        if wait > 0 and last:
            time.sleep(wait)
        last = time.monotonic()
        rec = ProvenanceRecord(t.url, t.kind, t.expected_license, t.note, mode, "error", retrieved=stamp)
        try:
            text = getter(t.url)
        except (urllib.error.URLError, TimeoutError, RuntimeError, ValueError) as exc:
            rec.license_evidence = f"error: {exc}"
            doc.records.append(rec)
            continue
        rec.sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
        rec.bytes = len(text.encode("utf-8"))
        ev = _evidence(text, t.expected_license)
        if ev:
            rec.status, rec.license_evidence = "archived", ev
        elif t.kind in INHERITS_REPO_LICENSE and text.strip():
            rec.status, rec.license_evidence = "archived", "inherits repository license (see webcomics README.md)"
        else:
            rec.status = "rejected_no_license"
        doc.records.append(rec)
    return doc


def write(doc: ProvenanceDoc, out: str | Path) -> Path:
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = asdict(doc)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="License-first provenance collector")
    ap.add_argument("--out", default="data/provenance.json")
    ap.add_argument("--mode", choices=("auto", "firecrawl", "direct", "offline"), default="auto")
    ap.add_argument("--max-pages", type=int, default=10)
    args = ap.parse_args(argv)
    doc = collect(mode=args.mode, max_pages=args.max_pages)
    path = write(doc, args.out)
    summary = {r.url: r.status for r in doc.records}
    print(json.dumps({"out": str(path), "records": summary}, indent=1))
    return 0 if all(r.status in ("archived", "static") for r in doc.records) else 1


if __name__ == "__main__":
    sys.exit(main())
