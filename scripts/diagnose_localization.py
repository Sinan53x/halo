#!/usr/bin/env python3
"""Offline diagnostics over saved ComicLoc evaluation reports.

Reads the frozen eval set plus saved per-sample outputs (``samples`` in each
``eval.json`` report), re-scores every sample with the untouched scorer
(:func:`comicloc.eval.metrics.score_scene`) and produces:

* per-model verification that re-scoring reproduces the saved metrics,
* exact "complete output" counts (right scene, exact dialogue+SFX id sets,
  nonempty text, every trimmed line within its character budget),
* length-budget statistics for every emitted line,
* SFX fill vs missing vs low-reference-overlap counts,
* paired page-level bootstrap confidence intervals for composite deltas
  (resample the 51 source pages with replacement, keeping each page's
  language variants together, recomputing all rate denominators and the
  corpus chrF++ inside each seed before averaging).

Usage:
    python scripts/diagnose_localization.py \
        --eval-file data/built/comicloc-scenes/eval.jsonl \
        --out data/diagnostics.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from comicloc.eval.metrics import (
    COMPOSITE_WEIGHTS,
    RATE_METRICS,
    aggregate_run,
    chrf_pp,
    chrf_stats,
    score_scene,
)
from comicloc.schema import ComicScene, LocalizationOutput

DEFAULT_EVAL_FILE = ROOT / "data" / "built" / "comicloc-scenes" / "eval.jsonl"
DEFAULT_OUT = ROOT / "data" / "diagnostics.json"

BOOT_SEED = 1213
BOOT_REPS = 10_000
CI_LO, CI_HI = 2.5, 97.5

# A filled SFX slot is flagged "low overlap" when the sentence-level chrF++
# between the emitted text and the recorded reference falls below this
# threshold (same pure-Python scorer as the corpus metric). Sensitivity
# counts at other cut-offs are reported alongside.
SFX_LOW_OVERLAP_CHRF = 20.0
SFX_SENSITIVITY_CHRF = (15.0, 25.0, 30.0)

CHRF_STAT_LEN = 3 * (6 + 2)  # (CHAR_ORDER + WORD_ORDER) triples

VERIFY_TOL = 1e-6

# Reports whose stem gets a named role in the write-up.
ROLE_BY_STEM = {
    "base": "base",
    "r4_soup_dpo_i1_i2": "r4_champion",
    "r6_soup_r5a_50_r6b_50": "r6_blend",
}


def rows_digest(rows: Sequence[dict[str, Any]]) -> str:
    """SHA-256 over canonical rows, identical to run_eval.rows_digest."""
    return hashlib.sha256(
        "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows).encode()
    ).hexdigest()


def load_eval_scenes(path: Path) -> tuple[list[ComicScene], str, list[dict[str, Any]]]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [ComicScene.from_dict(r) for r in rows], rows_digest(rows), rows


def page_key(scene_id: str) -> str:
    """Page identifier: strip the trailing language suffix (``_cn``/``_ja``/``_kr``)."""
    return scene_id.rsplit("_", 1)[0]


def lang_suffix(scene_id: str) -> str:
    return scene_id.rsplit("_", 1)[-1]


def page_index(scenes: Sequence[ComicScene]) -> tuple[list[str], np.ndarray]:
    pages: list[str] = []
    idx = np.zeros(len(scenes), dtype=np.int64)
    for i, s in enumerate(scenes):
        p = page_key(s.scene_id)
        if p not in pages:
            pages.append(p)
        idx[i] = pages.index(p)
    return pages, idx


# ---------------------------------------------------------------------------
# Report discovery / loading
# ---------------------------------------------------------------------------
def discover_report_paths(root: Path) -> list[Path]:
    """Locate saved main-eval reports, preferring workspace dirs over /tmp copies."""
    paths: list[Path] = sorted((root / "eval_results").glob("*.json"))
    for rdir in ("eval_results_r2", "eval_results_r3"):
        paths += sorted((root / rdir).glob("*.json"))
    for rdir, tmp in (
        ("eval_results_r4", None),
        ("eval_results_r5", Path("/tmp/comicloc-eval_r5")),
        ("eval_results_r6", Path("/tmp/comicloc-eval_r6")),
    ):
        base = root / rdir
        if not base.is_dir() and tmp is not None:
            base = tmp
        if base.is_dir():
            paths += sorted(base.glob("*/eval.json"))
    return paths


def report_label(path: Path, root: Path) -> str:
    if path.parent.name.startswith("eval_results") or path.name != "eval.json":
        return path.stem
    return path.parent.name


def report_round(label: str, path: Path) -> str:
    text = str(path)
    for tag in ("eval_results_r6", "comicloc-eval_r6"):
        if tag in text:
            return "r6"
    for tag in ("eval_results_r5", "comicloc-eval_r5"):
        if tag in text:
            return "r5"
    for tag, rnd in (("eval_results_r4", "r4"), ("eval_results_r3", "r3"), ("eval_results_r2", "r2")):
        if tag in text:
            return rnd
    return "r1" if label != "base" else "base"


def load_reports(root: Path, eval_sha: str) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Return (reports, skipped). A report is skipped unless it scored the same eval set."""
    reports: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for path in discover_report_paths(root):
        try:
            rep = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            skipped.append({"path": str(path), "reason": f"unreadable: {exc}"})
            continue
        label = report_label(path, root)
        if rep.get("eval_sha256") != eval_sha:
            skipped.append({"path": str(path), "reason": "eval_sha256 mismatch (different eval set)"})
            continue
        if not isinstance(rep.get("samples"), dict) or not rep["samples"]:
            skipped.append({"path": str(path), "reason": "no per-sample outputs stored"})
            continue
        rep["_label"] = label
        rep["_path"] = str(path)
        rep["_round"] = report_round(label, path)
        rep["_role"] = ROLE_BY_STEM.get(label, "candidate")
        reports.append(rep)
    order = {"base": 0, "r1": 1, "r2": 2, "r3": 3, "r4": 4, "r5": 5, "r6": 6}
    reports.sort(key=lambda r: (order.get(r["_round"], 9), r["_label"]))
    return reports, skipped


# ---------------------------------------------------------------------------
# Re-scoring and verification
# ---------------------------------------------------------------------------
def rescore_report(report: dict[str, Any], scenes: Sequence[ComicScene]) -> dict[int, list[Any]]:
    """Re-score every stored sample against the frozen scorer, aligned to scene order."""
    out: dict[int, list[Any]] = {}
    for seed_key, samples in report["samples"].items():
        sample_by_id = {s["scene_id"]: s for s in samples}
        missing = [sc.scene_id for sc in scenes if sc.scene_id not in sample_by_id]
        if missing:
            raise ValueError(f"report missing scenes for seed {seed_key}: {missing[:3]}")
        out[int(seed_key)] = [score_scene(sc, sample_by_id[sc.scene_id].get("final_text")) for sc in scenes]
    return out


VERIFY_METRICS = list(RATE_METRICS) + ["chrf_pp", "comicloc_score", "answered_rate"]


def verify_report(report: dict[str, Any], scores: dict[int, list[Any]]) -> dict[str, Any]:
    """Recompute run metrics per seed and compare against the saved per_seed block."""
    mismatches: list[dict[str, Any]] = []
    max_abs = 0.0
    for seed, scene_scores in scores.items():
        recomputed = aggregate_run(scene_scores)
        samples = report["samples"].get(str(seed), [])
        recomputed["answered_rate"] = (
            sum(s.get("final_text") is not None for s in samples) / len(samples) if samples else None
        )
        saved = (report.get("per_seed") or {}).get(str(seed), {})
        for m in VERIFY_METRICS:
            rv, sv = recomputed.get(m), saved.get(m)
            if rv is None and sv is None:
                continue
            if rv is None or sv is None or abs(float(rv) - float(sv)) > VERIFY_TOL:
                mismatches.append({"seed": seed, "metric": m, "saved": sv, "recomputed": rv})
            elif rv is not None:
                max_abs = max(max_abs, abs(float(rv) - float(sv)))
    return {
        "matches_saved_metrics": not mismatches,
        "mismatches": mismatches[:20],
        "n_mismatches": len(mismatches),
        "max_abs_diff": round(max_abs, 9),
    }


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def is_complete_output(scene: ComicScene, raw_output: str | None) -> bool:
    """Strict completeness: right scene, exactly the expected dialogue and SFX
    ids, nonempty text for each, and no trimmed text longer than its budget."""
    if raw_output is None:
        return False
    out, _ = LocalizationOutput.parse(raw_output, strict=True)
    if out is None or out.scene_id != scene.scene_id:
        return False
    trans = {t.id: (t.text_en or "") for t in out.translations}
    sfx = {t.id: (t.text_en or "") for t in out.sfx_translations}
    if set(trans) != {b.id for b in scene.bubbles} or set(sfx) != {s.id for s in scene.sfx}:
        return False
    for unit, table in [(u, trans) for u in scene.bubbles] + [(u, sfx) for u in scene.sfx]:
        text = table.get(unit.id, "").strip()
        if not text or len(text) > unit.char_budget:
            return False
    return True


def completeness(
    report: dict[str, Any],
    scenes: Sequence[ComicScene],
) -> dict[str, Any]:
    scene_by_id = {s.scene_id: s for s in scenes}
    total = complete = 0
    by_lang: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_episode: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    complete_ids: set[str] = set()
    for seed_key, samples in report["samples"].items():
        for s in samples:
            scene = scene_by_id[s["scene_id"]]
            ok = is_complete_output(scene, s.get("final_text"))
            total += 1
            complete += ok
            lang = lang_suffix(s["scene_id"])
            ep = scene_by_id[s["scene_id"]].episode_id
            by_lang[lang][0] += ok
            by_lang[lang][1] += 1
            by_episode[ep][0] += ok
            by_episode[ep][1] += 1
            if ok:
                complete_ids.add(f"{seed_key}:{s['scene_id']}")
    return {
        "complete": complete,
        "total": total,
        "rate": round(complete / total, 6) if total else None,
        "by_lang": {k: {"complete": v[0], "total": v[1]} for k, v in sorted(by_lang.items())},
        "by_episode": {k: {"complete": v[0], "total": v[1]} for k, v in sorted(by_episode.items())},
        "_complete_ids": complete_ids,
    }


def length_budgets(scores: dict[int, list[Any]]) -> dict[str, Any]:
    """Every emitted line vs its character budget, pooled across seeds."""
    stats: dict[str, Counter[str]] = {"all": Counter(), "bubble": Counter(), "sfx": Counter()}
    overruns: list[dict[str, Any]] = []
    for seed, scene_scores in scores.items():
        for sc in scene_scores:
            for it in sc.items:
                excess = it["length"] - it["char_budget"]
                over = not it["missing"] and excess > 0
                for bucket in ("all", it["kind"]):
                    st = stats[bucket]
                    st["units"] += 1
                    if it["missing"]:
                        st["missing"] += 1
                    else:
                        st["nonempty"] += 1
                        if over:
                            st["over_budget"] += 1
                            st["excess_chars"] += excess
                            st["max_excess"] = max(st["max_excess"], excess)
                        else:
                            st["within_budget"] += 1
                if over:
                    overruns.append(
                        {
                            "seed": seed,
                            "scene_id": sc.scene_id,
                            "id": it["id"],
                            "kind": it["kind"],
                            "length": it["length"],
                            "char_budget": it["char_budget"],
                            "excess": excess,
                            "text_en": it["text_en"],
                        }
                    )
    overruns.sort(key=lambda r: r["excess"], reverse=True)
    out: dict[str, Any] = {}
    for kind, st in stats.items():
        nonempty = st["nonempty"]
        out[kind] = {
            "units": st["units"],
            "nonempty": nonempty,
            "missing": st["missing"],
            "within_budget": st["within_budget"],
            "over_budget": st["over_budget"],
            "over_budget_share_of_nonempty": round(st["over_budget"] / nonempty, 6) if nonempty else None,
            "total_excess_chars": st["excess_chars"],
            "max_excess": st["max_excess"],
        }
    out["worst_overruns"] = overruns[:15]
    return out


def sfx_diagnostics(
    scores: dict[int, list[Any]],
    scenes: Sequence[ComicScene],
    *,
    threshold: float = SFX_LOW_OVERLAP_CHRF,
    sensitivity: Sequence[float] = SFX_SENSITIVITY_CHRF,
) -> dict[str, Any]:
    """SFX slots: filled vs missing, and filled slots below a sentence-level
    chrF++ overlap threshold against the recorded reference."""
    scene_by_id = {s.scene_id: s for s in scenes}
    slots = filled = missing = flagged = 0
    sens_counts = {t: 0 for t in sensitivity}
    missing_examples: list[dict[str, Any]] = []
    low_examples: list[dict[str, Any]] = []
    for seed, scene_scores in scores.items():
        for sc in scene_scores:
            scene = scene_by_id[sc.scene_id]
            refs = {u.id: u.reference_en for u in scene.sfx}
            for it in sc.items:
                if it["kind"] != "sfx":
                    continue
                slots += 1
                ref = refs.get(it["id"]) or ""
                hyp = it["text_en"]
                if it["missing"]:
                    missing += 1
                    for t in sens_counts:
                        sens_counts[t] += 0  # missing tracked separately
                    if len(missing_examples) < 10:
                        missing_examples.append(
                            {"seed": seed, "scene_id": sc.scene_id, "id": it["id"], "reference_en": ref}
                        )
                    continue
                filled += 1
                sent = chrf_pp(hyp, ref) if ref else 0.0
                for t in sens_counts:
                    sens_counts[t] += sent < t
                if sent < threshold:
                    flagged += 1
                    if len(low_examples) < 10:
                        low_examples.append(
                            {
                                "seed": seed,
                                "scene_id": sc.scene_id,
                                "id": it["id"],
                                "text_en": hyp,
                                "reference_en": ref,
                                "sentence_chrf_pp": round(sent, 2),
                            }
                        )
    return {
        "slots": slots,
        "filled": filled,
        "missing": missing,
        "overlap_rule": {
            "name": "sentence_chrf_pp",
            "threshold": threshold,
            "note": (
                "filled slot flagged when sentence-level chrF++(text_en, reference_en) "
                f"< {threshold}; computed with the same pure-Python scorer as the corpus metric"
            ),
        },
        "flagged_low_overlap": flagged,
        "flagged_share_of_filled": round(flagged / filled, 6) if filled else None,
        "sensitivity_flagged_at": {f"chrf_pp<{t}": c for t, c in sens_counts.items()},
        "missing_examples": missing_examples,
        "low_overlap_examples": low_examples,
    }


def error_histogram(scores: dict[int, list[Any]]) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for scene_scores in scores.values():
        for sc in scene_scores:
            for e in sc.parse_errors:
                counter[e.split(":")[0]] += 1
    if not counter:
        counter["<none>"] += 0
    return dict(counter.most_common(15))


def diagnose_report(
    report: dict[str, Any],
    scores: dict[int, list[Any]],
    scenes: Sequence[ComicScene],
) -> dict[str, Any]:
    agg = report.get("aggregate") or {}
    primary = agg.get("comicloc_score") or {}
    comp = completeness(report, scenes)
    complete_ids = comp.pop("_complete_ids")
    return {
        "label": report["_label"],
        "path": report["_path"],
        "round": report["_round"],
        "role": report["_role"],
        "model": report.get("model"),
        "primary_mean": primary.get("mean"),
        "primary_std": primary.get("std"),
        "verification": verify_report(report, scores),
        "complete_outputs": comp,
        "length_budgets": length_budgets(scores),
        "sfx": sfx_diagnostics(scores, scenes),
        "parse_error_histogram": error_histogram(scores),
        "_scores": scores,
        "_complete_ids": complete_ids,
    }


# ---------------------------------------------------------------------------
# Paired page bootstrap
# ---------------------------------------------------------------------------
def prepare_page_sums(
    scores: dict[int, list[Any]],
    page_of: np.ndarray,
    n_pages: int,
) -> dict[int, tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]]:
    """Per seed: per-page sums and scene counts for each rate metric, plus the
    per-page summed chrF++ sufficient statistics. A resampled corpus's metrics
    are rebuilt from these so every denominator and the corpus chrF++ are
    recomputed inside the resample."""
    out: dict[int, Any] = {}
    for seed, scene_scores in scores.items():
        sums = {m: np.zeros(n_pages) for m in RATE_METRICS}
        cnts = {m: np.zeros(n_pages) for m in RATE_METRICS}
        cstats = np.zeros((n_pages, CHRF_STAT_LEN))
        for i, sc in enumerate(scene_scores):
            p = page_of[i]
            vals = {
                "json_valid_rate": sc.json_valid,
                "bubble_coverage_rate": sc.bubble_coverage,
                "sfx_coverage_rate": sc.sfx_coverage,
                "glossary_consistency_rate": sc.glossary_consistency,
                "zero_residual_script_rate": sc.zero_residual,
                "bubble_fit_rate": sc.bubble_fit,
                "injection_pass_rate": sc.injection_pass,
            }
            for m, v in vals.items():
                if v is not None:
                    sums[m][p] += float(v)
                    cnts[m][p] += 1.0
            st = np.zeros(CHRF_STAT_LEN)
            for hyp, ref in sc.chrf_pairs:
                st += np.asarray(chrf_stats(hyp, ref), dtype=float)
            cstats[p] += st
        out[seed] = (sums, cnts, cstats)
    return out


def _batch_chrf_pp_unit(stats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Corpus chrF++/100 for each row of summed stats; also returns validity mask."""
    hyp = stats[:, 0::3]
    ref = stats[:, 1::3]
    mat = stats[:, 2::3]
    valid = (hyp > 0) & (ref > 0)
    eff = valid.sum(axis=1)
    prec = np.where(eff > 0, np.where(valid, mat / np.maximum(hyp, 1), 0).sum(1) / np.maximum(eff, 1), 0.0)
    rec = np.where(eff > 0, np.where(valid, mat / np.maximum(ref, 1), 0).sum(1) / np.maximum(eff, 1), 0.0)
    beta2 = 4.0
    has = eff > 0
    chrf = np.where(
        has & (prec + rec > 0),
        100.0 * (1 + beta2) * prec * rec / np.maximum(beta2 * prec + rec, 1e-12),
        0.0,
    )
    return chrf / 100.0, has


def batch_composites(
    prepped: tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray],
    draws: np.ndarray,
) -> np.ndarray:
    """Composite score for every row of page draws, for one seed."""
    sums, cnts, cstats = prepped
    chrf_unit, chrf_has = _batch_chrf_pp_unit(cstats[draws].sum(axis=1))
    num = np.zeros(len(draws))
    den = np.zeros(len(draws))
    for m, w in COMPOSITE_WEIGHTS.items():
        if m == "chrf_pp_unit":
            num += w * chrf_unit
            den += w * chrf_has
        else:
            s = sums[m][draws].sum(axis=1)
            c = cnts[m][draws].sum(axis=1)
            has = c > 0
            num += w * np.where(has, s / np.maximum(c, 1), 0.0)
            den += w * has
    return num / np.maximum(den, 1e-12)


def paired_page_bootstrap(
    prepped_a: dict[int, Any],
    prepped_b: dict[int, Any],
    seeds: Sequence[int],
    n_pages: int,
    *,
    n_boot: int = BOOT_REPS,
    rng_seed: int = BOOT_SEED,
    ci: tuple[float, float] = (CI_LO, CI_HI),
) -> dict[str, Any]:
    """Paired bootstrap of mean-over-seeds composite delta (B minus A).

    One set of page resamples is drawn and applied to both models; within each
    replicate and seed, every rate denominator and the corpus chrF++ are
    recomputed from the resampled scenes before the per-seed composites are
    averaged."""
    rng = np.random.default_rng(rng_seed)
    draws = rng.integers(0, n_pages, size=(n_boot, n_pages))
    delta = np.zeros(n_boot)
    for seed in seeds:
        delta += batch_composites(prepped_b[seed], draws) - batch_composites(prepped_a[seed], draws)
    delta /= len(seeds)
    full = np.arange(n_pages)[None, :]
    point = float(
        np.mean([batch_composites(prepped_b[s], full)[0] for s in seeds])
        - np.mean([batch_composites(prepped_a[s], full)[0] for s in seeds])
    )
    lo, hi = np.percentile(delta, list(ci))
    return {
        "point_estimate": round(point, 6),
        "boot_mean": round(float(delta.mean()), 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "n_boot": n_boot,
        "rng_seed": rng_seed,
        "n_pages": n_pages,
        "excludes_zero": bool(lo > 0 or hi < 0),
        "share_positive": round(float((delta > 0).mean()), 4),
    }


# ---------------------------------------------------------------------------
# Cross-model examples
# ---------------------------------------------------------------------------
def cross_model_examples(diags: dict[str, dict[str, Any]]) -> dict[str, Any]:
    labels = list(diags)
    comp = {k: v["_complete_ids"] for k, v in diags.items()}
    base = next((k for k in labels if diags[k]["role"] == "base"), None)
    r4 = next((k for k in labels if diags[k]["role"] == "r4_champion"), None)
    r6 = next((k for k in labels if diags[k]["role"] == "r6_blend"), None)
    out: dict[str, Any] = {}
    if base and r4 and r6:
        universe = set()
        for d in diags.values():
            universe |= d["_complete_ids"]
        # universal sample id space = all seed:scene pairs seen anywhere
        fixed_by_both = (comp[r4] & comp[r6]) - comp[base]
        persistent = universe - (comp[base] | comp[r4] | comp[r6])
        r6_only = (comp[r6] - comp[r4]) - comp[base]
        r4_only = (comp[r4] - comp[r6]) - comp[base]
        regressions_r6_vs_r4 = comp[r4] - comp[r6]
        out = {
            "base_incomplete_but_r4_and_r6_complete": {
                "count": len(fixed_by_both),
                "examples": sorted(fixed_by_both)[:12],
            },
            "r6_complete_where_r4_not": {
                "count": len(r6_only),
                "examples": sorted(r6_only)[:12],
            },
            "r4_complete_where_r6_not": {
                "count": len(r4_only),
                "examples": sorted(r4_only)[:12],
            },
            "complete_in_r4_but_regressed_in_r6": {
                "count": len(regressions_r6_vs_r4),
                "examples": sorted(regressions_r6_vs_r4)[:12],
            },
            "incomplete_in_all_three": {
                "count": len(persistent),
                "examples": sorted(persistent)[:12],
            },
        }
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def build_diagnostics(
    eval_file: Path,
    root: Path,
    *,
    n_boot: int = BOOT_REPS,
    rng_seed: int = BOOT_SEED,
    extra_reports: Sequence[str] = (),
) -> dict[str, Any]:
    scenes, eval_sha, _rows = load_eval_scenes(eval_file)
    pages, page_of = page_index(scenes)
    reports, skipped = load_reports(root, eval_sha)
    for extra in extra_reports:
        p = Path(extra)
        rep = json.loads(p.read_text(encoding="utf-8"))
        if rep.get("eval_sha256") != eval_sha or not rep.get("samples"):
            skipped.append({"path": str(p), "reason": "sha mismatch or no samples"})
            continue
        rep["_label"] = p.parent.name if p.name == "eval.json" else p.stem
        rep["_path"] = str(p)
        rep["_round"] = "extra"
        rep["_role"] = "candidate"
        reports.append(rep)
    if not reports:
        raise SystemExit("no eval reports with matching eval_sha256 and samples were found")

    diags: dict[str, dict[str, Any]] = {}
    prepped: dict[str, dict[int, Any]] = {}
    for rep in reports:
        label = rep["_label"]
        scores = rescore_report(rep, scenes)
        diags[label] = diagnose_report(rep, scores, scenes)
        prepped[label] = prepare_page_sums(diags[label]["_scores"], page_of, len(pages))

    base_label = next((k for k, d in diags.items() if d["role"] == "base"), None)
    r4_label = next((k for k, d in diags.items() if d["role"] == "r4_champion"), None)
    r6_label = next((k for k, d in diags.items() if d["role"] == "r6_blend"), None)

    seeds = sorted(next(iter(prepped.values())).keys())
    comparisons: list[dict[str, Any]] = []
    pairs: list[tuple[str, str]] = []
    if base_label:
        for label in diags:
            if label != base_label:
                pairs.append((label, base_label))
    if r4_label:
        for label, d in diags.items():
            if d["round"] in ("r5", "r6"):
                pairs.append((label, r4_label))
    seen: set[tuple[str, str]] = set()
    for b_label, a_label in pairs:
        if (b_label, a_label) in seen or b_label == a_label:
            continue
        seen.add((b_label, a_label))
        res = paired_page_bootstrap(
            prepped[a_label], prepped[b_label], seeds, len(pages), n_boot=n_boot, rng_seed=rng_seed
        )
        comparisons.append({"delta": f"{b_label} - {a_label}", **res})

    examples = cross_model_examples(diags)

    models_out: dict[str, Any] = {}
    for label, d in diags.items():
        d = {k: v for k, v in d.items() if not k.startswith("_")}
        models_out[label] = d

    headline = {}
    for name, label in (("base", base_label), ("r4_champion", r4_label), ("r6_blend", r6_label)):
        if label:
            d = diags[label]
            headline[name] = {
                "label": label,
                "composite_mean": d["primary_mean"],
                "complete_outputs": f"{d['complete_outputs']['complete']}/{d['complete_outputs']['total']}",
            }
    key_cmp = next((c for c in comparisons if r6_label and r4_label and c["delta"] == f"{r6_label} - {r4_label}"), None)
    if key_cmp:
        headline["r6_minus_r4_bootstrap"] = key_cmp

    return {
        "generated_by": "scripts/diagnose_localization.py",
        "eval_file": str(eval_file),
        "eval_sha256": eval_sha,
        "n_scenes": len(scenes),
        "n_pages": len(pages),
        "languages": sorted({lang_suffix(s.scene_id) for s in scenes}),
        "bootstrap": {
            "method": (
                "paired page-level bootstrap: np.random.default_rng(seed).integers(0, 51, size=(n_boot, 51)); "
                "each resample draws 51 source pages with replacement and keeps all of a page's language "
                "variants together; per replicate every rate denominator and the corpus chrF++ are "
                "recomputed inside each seed before per-seed composites are averaged"
            ),
            "n_boot": n_boot,
            "rng_seed": rng_seed,
            "ci": "percentile 2.5/97.5",
        },
        "completeness_rule": (
            "output parses as strict LocalizationOutput, scene_id matches, emitted dialogue and SFX id "
            "sets equal the expected sets exactly, every expected id has nonempty text, and no trimmed "
            "text is longer than its char_budget"
        ),
        "headline": headline,
        "skipped_reports": skipped,
        "models": models_out,
        "bootstrap_comparisons": comparisons,
        "cross_model_examples": examples,
        "caveats": [
            (
                "the held-out set covers 135 scenes drawn from only 51 pages in 7 Pepper&Carrot episodes; "
                "page-level bootstrap intervals treat pages, not scenes, as the sampling unit"
            ),
            "R5/R6 candidates were selected using this same eval set, so deltas are optimistically biased",
            (
                "complete_outputs measures editing workload only: it does not check translation quality, "
                "lettering geometry, or rendered output"
            ),
            (
                "the SFX low-overlap flag is a mechanical sentence-chrF++ screen against the recorded "
                "reference, not a reviewer judgement of appropriateness"
            ),
            (
                "injection_pass_rate is undefined on this set (no adversarial scenes) and drops out of the "
                "composite via weight renormalisation"
            ),
        ],
    }


def print_summary(diag: dict[str, Any]) -> None:
    print(f"eval_sha256={diag['eval_sha256'][:16]}  scenes={diag['n_scenes']}  pages={diag['n_pages']}")
    print(f"skipped reports: {len(diag['skipped_reports'])}")
    hdr = f"{'model':32s} {'round':4s} {'composite':>9s} {'complete':>9s} {'sfx fill':>9s} {'sfx lowov':>9s} {'over-budget':>11s}"
    print(hdr)
    print("-" * len(hdr))
    for label, d in diag["models"].items():
        sfx = d["sfx"]
        lb = d["length_budgets"]["all"]
        pm = d["primary_mean"]
        print(
            f"{label:32s} {d['round']:4s} {pm if pm is None else round(pm, 4):>9} "
            f"{d['complete_outputs']['complete']:>4}/{d['complete_outputs']['total']:<4} "
            f"{sfx['filled']:>4}/{sfx['slots']:<4} {sfx['flagged_low_overlap']:>9} "
            f"{lb['over_budget']:>5}/{lb['nonempty']:<5}"
        )
    print("\nbootstrap deltas (95% CI):")
    for c in diag["bootstrap_comparisons"]:
        mark = " *" if not c["excludes_zero"] else ""
        print(f"  {c['delta']:58s} {c['point_estimate']:+.5f}  [{c['ci95'][0]:+.5f}, {c['ci95'][1]:+.5f}]{mark}")
    bad = [k for k, d in diag["models"].items() if not d["verification"]["matches_saved_metrics"]]
    print("\nre-score verification: " + ("all reports reproduce saved metrics" if not bad else f"MISMATCH: {bad}"))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL_FILE)
    p.add_argument("--root", type=Path, default=ROOT, help="workspace root holding eval_results*/ dirs")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--n-boot", type=int, default=BOOT_REPS)
    p.add_argument("--seed", type=int, default=BOOT_SEED)
    p.add_argument("--report", action="append", default=[], help="extra report path to include")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    diag = build_diagnostics(
        args.eval_file,
        args.root,
        n_boot=args.n_boot,
        rng_seed=args.seed,
        extra_reports=args.report,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(diag)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
