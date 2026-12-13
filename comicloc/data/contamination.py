"""Exact / near-duplicate contamination checks and a row-metadata audit.

- Exact: SHA-1 of NFKC-normalised, lower-cased text with whitespace and
  punctuation removed (scene level: all bubble + SFX source text in order).
- Near: character n-gram shingles, 64-permutation MinHash with LSH banding to
  propose candidates, then exact Jaccard verification.
- Episode leakage: an ``episode_id`` present in more than one split.
- Audit: sample N raw JSONL rows and verify every required metadata field,
  license-specific provenance (CC BY 4.0 attribution for Pepper&Carrot,
  generator metadata for synthetic rows) and budget sanity.

CLI::

    python -m comicloc.data.contamination --data data/peppercarrot [--fresh path.jsonl]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from comicloc.data import PEPPERCARROT_LICENSE, SPLITS, SYNTHETIC_LICENSE
from comicloc.schema import ComicScene

_MERSENNE = (1 << 61) - 1


def normalize_text(text: str) -> str:
    """NFKC, lowercase, drop whitespace / punctuation / symbols."""
    t = unicodedata.normalize("NFKC", text).lower()
    return "".join(ch for ch in t if not (ch.isspace() or unicodedata.category(ch)[0] in "PSZ"))


def text_hash(text: str) -> str:
    return hashlib.sha1(normalize_text(text).encode("utf-8")).hexdigest()


def scene_text(scene: ComicScene) -> str:
    parts = [b.text_src for b in sorted(scene.bubbles, key=lambda b: b.order)]
    parts += [s.text_src for s in sorted(scene.sfx, key=lambda s: s.order)]
    return "\n".join(parts)


def char_ngrams(text: str, n: int = 3) -> set[str]:
    t = normalize_text(text)
    if len(t) <= n:
        return {t} if t else set()
    return {t[i : i + n] for i in range(len(t) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


class MinHasher:
    """Deterministic MinHash over string shingles (universal hashing mod 2^61-1)."""

    def __init__(self, num_perm: int = 64, seed: int = 1) -> None:
        rng = random.Random(seed)
        self.params = [(rng.randrange(1, _MERSENNE), rng.randrange(0, _MERSENNE)) for _ in range(num_perm)]

    @staticmethod
    def _h(shingle: str) -> int:
        return int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big")

    def signature(self, shingles: Iterable[str]) -> tuple[int, ...]:
        hs = [self._h(s) for s in shingles]
        if not hs:
            return tuple(_MERSENNE for _ in self.params)
        return tuple(min((a * h + b) % _MERSENNE for h in hs) for a, b in self.params)


@dataclass
class Item:
    key: str  # scene_id or scene_id/bubble_id
    split: str
    episode_id: str
    text: str


@dataclass
class ContaminationReport:
    level: str
    exact: list[dict[str, Any]] = field(default_factory=list)
    near: list[dict[str, Any]] = field(default_factory=list)
    episode_leaks: list[dict[str, Any]] = field(default_factory=list)
    compared: dict[str, int] = field(default_factory=dict)
    english_exact: list[dict[str, Any]] = field(default_factory=list)
    english_near: list[dict[str, Any]] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not (self.exact or self.near or self.episode_leaks or self.english_exact or self.english_near)

    def to_dict(self) -> dict[str, Any]:
        return {"level": self.level, "clean": self.clean, "compared": self.compared,
                "exact": self.exact, "near": self.near, "episode_leaks": self.episode_leaks,
                "english_exact": self.english_exact, "english_near": self.english_near}


def _items(scenes: Iterable[ComicScene], split: str, level: str, min_chars: int) -> list[Item]:
    out: list[Item] = []
    for s in scenes:
        if level == "scene":
            out.append(Item(s.scene_id, split, s.episode_id, scene_text(s)))
        else:
            for b in [*s.bubbles, *s.sfx]:
                out.append(Item(f"{s.scene_id}/{b.id}", split, s.episode_id, b.text_src))
    return [it for it in out if len(normalize_text(it.text)) >= min_chars]


def episode_leaks(splits: Mapping[str, Iterable[ComicScene]]) -> list[dict[str, Any]]:
    where: dict[str, set[str]] = defaultdict(set)
    for split, rows in splits.items():
        for s in rows:
            where[s.episode_id].add(split)
    return [{"episode_id": e, "splits": sorted(v)} for e, v in sorted(where.items()) if len(v) > 1]


def check_contamination(
    reference: Mapping[str, Sequence[ComicScene]],
    protected: Mapping[str, Sequence[ComicScene]],
    *,
    level: str = "scene",
    threshold: float = 0.8,
    ngram: int = 3,
    min_chars: int | None = None,
    num_perm: int = 64,
    bands: int = 16,
    english_references: bool = True,
    english_min_chars: int = 20,
) -> ContaminationReport:
    """Compare ``reference`` splits (e.g. train) against ``protected`` splits (val/eval/fresh).

    ``level`` is ``scene`` (whole-page text) or ``bubble`` (each bubble / SFX).
    Very short strings (``min_chars``; default 12 for bubbles, 20 for scenes) are
    ignored: interjections like "Ah!" legitimately recur across episodes.
    """
    if level not in ("scene", "bubble"):
        raise ValueError("level must be 'scene' or 'bubble'")
    min_chars = (20 if level == "scene" else 12) if min_chars is None else min_chars
    ref_items = [it for split, rows in reference.items() for it in _items(rows, split, level, min_chars)]
    prot_items = [it for split, rows in protected.items() for it in _items(rows, split, level, min_chars)]
    report = ContaminationReport(level=level, compared={"reference": len(ref_items), "protected": len(prot_items)})
    report.episode_leaks = episode_leaks({**reference, **protected})

    exact_index: dict[str, list[Item]] = defaultdict(list)
    for it in ref_items:
        exact_index[text_hash(it.text)].append(it)
    exact_pairs: set[tuple[str, str]] = set()
    for p in prot_items:
        for r in exact_index.get(text_hash(p.text), []):
            if r.episode_id == p.episode_id and r.split == p.split:
                continue
            exact_pairs.add((r.key, p.key))
            report.exact.append({"reference": r.key, "protected": p.key, "protected_split": p.split, "text": p.text[:120]})

    hasher = MinHasher(num_perm=num_perm)
    rows_per_band = max(1, num_perm // bands)
    ref_sh = [char_ngrams(it.text, ngram) for it in ref_items]
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    for idx, sh in enumerate(ref_sh):
        sig = hasher.signature(sh)
        for b in range(bands):
            buckets[(b, sig[b * rows_per_band : (b + 1) * rows_per_band])].append(idx)
    for p in prot_items:
        psh = char_ngrams(p.text, ngram)
        sig = hasher.signature(psh)
        cands: set[int] = set()
        for b in range(bands):
            cands.update(buckets.get((b, sig[b * rows_per_band : (b + 1) * rows_per_band]), []))
        for idx in sorted(cands):
            r = ref_items[idx]
            if (r.key, p.key) in exact_pairs or (r.episode_id == p.episode_id and r.split == p.split):
                continue
            sim = jaccard(ref_sh[idx], psh)
            if sim >= threshold:
                report.near.append({"reference": r.key, "protected": p.key, "protected_split": p.split,
                                    "jaccard": round(sim, 3), "text": p.text[:120]})

    if english_references:
        def as_english(rows: Sequence[ComicScene]) -> list[ComicScene]:
            converted: list[ComicScene] = []
            for scene in rows:
                row = copy.deepcopy(scene)
                for unit in list(row.bubbles) + list(row.sfx):
                    unit.text_src = unit.reference_en or ""
                converted.append(row)
            return converted

        english_report = check_contamination(
            {split: as_english(rows) for split, rows in reference.items()},
            {split: as_english(rows) for split, rows in protected.items()},
            level=level,
            threshold=threshold,
            ngram=ngram,
            min_chars=max(english_min_chars, min_chars),
            num_perm=num_perm,
            bands=bands,
            english_references=False,
        )
        report.english_exact = english_report.exact
        report.english_near = english_report.near
    return report


def filter_contaminated(train: Sequence[ComicScene], protected: Mapping[str, Sequence[ComicScene]], *, threshold: float = 0.8) -> tuple[list[ComicScene], list[str]]:
    """Drop *train* scenes that (near-)duplicate any protected scene. Eval stays untouched."""
    rep = check_contamination({"train": train}, protected, level="scene", threshold=threshold)
    bad = {x["reference"] for x in rep.exact + rep.near + rep.english_exact + rep.english_near}
    return [s for s in train if s.scene_id not in bad], sorted(bad)


# --------------------------------------------------------------------------- audit

REQUIRED_FIELDS = ("scene_id", "episode_id", "page_num", "source_lang", "target_lang", "source", "license",
                   "attribution", "split", "bubbles", "sfx", "generator_model", "generation_prompt_version")
LICENSE_BY_SOURCE = {
    "peppercarrot": PEPPERCARROT_LICENSE,
    "nebius_synthetic": SYNTHETIC_LICENSE,
    "openai_synthetic": SYNTHETIC_LICENSE,
    "fresh_eval_synthetic": SYNTHETIC_LICENSE,
}


def audit_row(row: Mapping[str, Any]) -> list[str]:
    """Return audit errors for one raw JSONL row (empty list == pass)."""
    sid = str(row.get("scene_id", "?"))
    errs = [f"{sid}: missing field {f}" for f in REQUIRED_FIELDS if f not in row]
    if errs:
        return errs
    source = row["source"]
    if source not in LICENSE_BY_SOURCE:
        errs.append(f"{sid}: unknown source {source!r}")
    elif row["license"] != LICENSE_BY_SOURCE[source]:
        errs.append(f"{sid}: license {row['license']!r} != {LICENSE_BY_SOURCE[source]!r}")
    if row["split"] not in SPLITS:
        errs.append(f"{sid}: bad split {row['split']!r}")
    if row["target_lang"] != "en" or row["source_lang"] not in ("ko", "zh", "ja"):
        errs.append(f"{sid}: bad language pair")
    if not isinstance(row["page_num"], int) or row["page_num"] < 0:
        errs.append(f"{sid}: bad page_num")
    if not str(row["episode_id"]).strip() or not sid.startswith(str(row["episode_id"])):
        errs.append(f"{sid}: scene_id does not start with episode_id")
    attribution = str(row["attribution"])
    if source == "peppercarrot":
        for needle in ("David Revoy", "peppercarrot.com", "CC BY 4.0"):
            if needle not in attribution:
                errs.append(f"{sid}: attribution missing {needle!r}")
        if row["generator_model"] is not None or row["generation_prompt_version"] is not None:
            errs.append(f"{sid}: real row must not carry generator metadata")
        extra = row.get("extra") or {}
        if not str(extra.get("svg_url", "")).startswith("https://www.peppercarrot.com/"):
            errs.append(f"{sid}: missing source svg_url provenance")
    else:
        if not row["generator_model"] or not row["generation_prompt_version"]:
            errs.append(f"{sid}: synthetic row missing generator_model / generation_prompt_version")
        if not attribution:
            errs.append(f"{sid}: empty attribution")
    items = list(row["bubbles"]) + list(row["sfx"])
    if not items:
        errs.append(f"{sid}: no bubbles or sfx")
    ids = [str(i.get("id")) for i in items]
    if len(ids) != len(set(ids)):
        errs.append(f"{sid}: duplicate item ids")
    for i in items:
        iid = i.get("id")
        if not str(i.get("text_src", "")).strip():
            errs.append(f"{sid}/{iid}: empty text_src")
        budget = i.get("char_budget")
        if not isinstance(budget, int) or budget < 2:
            errs.append(f"{sid}/{iid}: bad char_budget")
        elif i.get("reference_en") and len(i["reference_en"]) > budget:
            errs.append(f"{sid}/{iid}: reference_en exceeds char_budget")
    return errs


@dataclass
class AuditReport:
    total_rows: int
    checked: int
    errors: list[str]
    duplicate_scene_ids: list[str]

    @property
    def ok(self) -> bool:
        return not self.errors and not self.duplicate_scene_ids

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "total_rows": self.total_rows, "checked": self.checked,
                "errors": self.errors[:50], "n_errors": len(self.errors), "duplicate_scene_ids": self.duplicate_scene_ids}


def audit_rows(rows: Sequence[Mapping[str, Any]], *, sample_size: int = 100, seed: int = 0) -> AuditReport:
    """Audit a deterministic random sample of ``sample_size`` rows (all rows if fewer)."""
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[str(r.get("scene_id"))] += 1
    dups = sorted(k for k, v in counts.items() if v > 1)
    sample = list(rows) if len(rows) <= sample_size else random.Random(seed).sample(list(rows), sample_size)
    errors = [e for r in sample for e in audit_row(r)]
    return AuditReport(total_rows=len(rows), checked=len(sample), errors=errors, duplicate_scene_ids=dups)


def load_split_dir(data_dir: str | Path) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        path = Path(data_dir) / f"{split}.jsonl"
        if path.exists():
            out[split] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Contamination + metadata audit")
    ap.add_argument("--data", action="append", required=True, help="dir with train/val/eval.jsonl (repeatable)")
    ap.add_argument("--fresh", action="append", default=[], help="extra fresh-eval JSONL file(s) to protect")
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--audit-size", type=int, default=100)
    args = ap.parse_args(argv)
    raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in args.data:
        for split, rows in load_split_dir(d).items():
            raw[split].extend(rows)
    for f in args.fresh:
        raw["fresh"].extend(json.loads(line) for line in Path(f).read_text(encoding="utf-8").splitlines() if line.strip())
    scenes = {k: [ComicScene.from_dict(r) for r in v] for k, v in raw.items()}
    protected = {k: v for k, v in scenes.items() if k != "train"}
    result = {
        "scene": check_contamination({"train": scenes.get("train", [])}, protected, level="scene", threshold=args.threshold).to_dict(),
        "bubble": check_contamination({"train": scenes.get("train", [])}, protected, level="bubble", threshold=args.threshold).to_dict(),
        "audit": audit_rows([r for v in raw.values() for r in v], sample_size=args.audit_size).to_dict(),
    }
    for lvl in ("scene", "bubble"):
        result[lvl]["n_exact"] = len(result[lvl]["exact"])
        result[lvl]["n_near"] = len(result[lvl]["near"])
        result[lvl]["exact"] = result[lvl]["exact"][:20]
        result[lvl]["near"] = result[lvl]["near"][:20]
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0 if result["audit"]["ok"] and not result["scene"]["episode_leaks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
