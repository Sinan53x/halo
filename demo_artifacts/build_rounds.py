"""Build demo-app/public/data/rounds.json: the compact Rounds 5-6 evaluation summary.

Discovery is mechanical: every directory under ``eval_results_r4/``, ``eval_results_r5/`` and
``eval_results_r6/`` that holds all three reports (``eval.json`` held-out 135 scenes,
``fresh_eval.json`` 25 fresh scenes, ``general_cap.json`` 24 retention items) becomes one arm.
Incomplete directories are listed under ``skipped`` with the missing files. The Modal staging
copies ``/tmp/comicloc-eval_r{5,6}/`` are scanned as a fallback so the build also works before
the reports are copied into the repo; repo copies win on a name clash.

    uv run --offline python demo_artifacts/build_rounds.py

Strict counts use the same parsed-output check as scripts/diagnose_localization.py.
The SFX overlap flag comes directly from each saved adequacy_errors list.
"""
from __future__ import annotations

import difflib
import glob
import sys
import json
import os
import re
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

sys.path.insert(0, ROOT)
from comicloc.schema import ComicScene  # noqa: E402
from scripts.diagnose_localization import is_complete_output  # noqa: E402

OUT_JSON = os.path.join(ROOT, "demo-app", "public", "data", "rounds.json")
EVAL_SCENES = os.path.join(ROOT, "data", "built", "comicloc-scenes", "eval.jsonl")
WC_AUDIT_R4 = os.path.join(ROOT, "data", "wc_audit_report_r4.json")

REQUIRED = ("eval.json", "fresh_eval.json", "general_cap.json")
ANCHOR_KEY = "r4_soup_dpo_i1_i2"  # R4 Champion Soup: the judged model, delta reference for every late arm

# Search roots in priority order; the first directory that supplies an arm name wins.
ROUND_ROOTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("R4", ("eval_results_r4",)),
    ("R5", ("eval_results_r5", "/tmp/comicloc-eval_r5")),
    ("R6", ("eval_results_r6", "/tmp/comicloc-eval_r6")),
)

# Held-out metrics kept per arm beyond the composite (compact head-to-head table).
SUB_METRICS = (
    "answered_rate",
    "json_valid_rate",
    "bubble_coverage_rate",
    "sfx_coverage_rate",
    "glossary_consistency_rate",
    "zero_residual_script_rate",
    "bubble_fit_rate",
    "tool_error_rate",
    "mean_tool_calls",
    "chrf_pp",
)

RECIPES: dict[str, dict[str, Any]] = {
    "R5": {
        "title": "Round 5 · DPO(RPO) on 1,173 pairs incl. a Claude Sonnet 5.5 SFX teacher",
        "summary": (
            "Follow-up preference optimization on the R4 lineage: LoRA and full RPO arms trained from the "
            "R4 champion soup and from the WC-ReST-EM arm, plus weight soups of the ep1/ep2 pairs."
        ),
    },
    "R6": {
        "title": "Round 6 · 558 tight-fit DPO pairs and weight blends",
        "summary": (
            "Bubble-fit pairs (chosen mean fit 0.97 vs rejected 0.57) trained from R4 and from R5-A, plus "
            "weight blends. The R6 blend averages R5-A checkpoint 280 and R6-B checkpoint 136, both trained "
            "from R4 - the strongest editing-workload case, not a composite win."
        ),
    },
}

_PAIR_MANIFESTS = {
    "R5": "data/built-r5/dpo_sonnet_sfx_wc_r5_manifest.json",
    "R6": "data/built-r6/dpo_tightfit_wc_r6_manifest.json",
}


# Labels for the known arms; anything unexpected still gets a mechanical fallback label.
LABELS: dict[str, str] = {
    "r4_sft_ep1": "R4 SFT Ep1 · GPT-4.1 Best-of-N distilled",
    "r4_rest_em_det_ep2": "R4 Det-ReST-EM Ep2 · deterministic filter",
    "r4_rest_em_wc_ep2": "R4 WC-ReST-EM Ep2 · live WC filter",
    "r4_dpo_wc_ep2": "R4 WC-DPO Iter-1 Ep2",
    "r4_dpo_iter2_from_restem_ep1": "R4 WC-DPO Iter-2 Ep1",
    "r4_soup_dpo_i1_i2": "R4 Champion Soup · 50/50 DPO-I1 + DPO-I2",
    "r5_lora_rpo_from_soup_ep1": "R5 LoRA-RPO · from R4 soup · ep1",
    "r5_lora_rpo_from_soup_ep2": "R5 LoRA-RPO · from R4 soup · ep2",
    "r5_lora_rpo_from_restem_ep1": "R5 LoRA-RPO · from WC-ReST-EM · ep1",
    "r5_lora_rpo_from_restem_ep2": "R5 LoRA-RPO · from WC-ReST-EM · ep2",
    "r5_full_rpo_from_soup_ep1": "R5 full-RPO · from R4 soup · ep1",
    "r5_full_rpo_from_soup_ep2": "R5 full-RPO · from R4 soup · ep2",
    "r5_soup_ep1_5050": "R5 soup · ep1 LoRA arms · 50/50",
    "r5_soup_ep2_5050": "R5 soup · ep2 LoRA arms · 50/50",
    "r5_soup_ep2_3565": "R5 soup · ep2 LoRA arms · 35/65",
    "r6_tightfit_from_r4_ep1": "R6 tight-fit DPO · from R4 · ep1",
    "r6_tightfit_from_r4_ep2": "R6 tight-fit DPO · from R4 · ep2",
    "r6_tightfit_from_r5a_ep1": "R6 tight-fit DPO · from R5-A · ep1",
    "r6_tightfit_from_r5a_ep2": "R6 tight-fit DPO · from R5-A · ep2",
    "r6_soup_r5a_50_r6b_50": "R6 blend · R5-A ckpt-280 + R6-B ckpt-136 · 50/50",
    "r6_soup_r4_50_r6a_50": "R6 soup · R4 champion 50 + R6-A 50",
    "r6_soup_r4_65_r6b_35": "R6 soup · R4 champion 65 + R6-B 35",
}


def _label(key: str) -> str:
    """Human label from the arm directory name; falls back to the key itself."""
    if key in LABELS:
        return LABELS[key]
    m = re.fullmatch(r"r(\d)_(.+)", key)
    return f"R{m.group(1)} {m.group(2).replace('_', ' ')}" if m else key.replace("_", " ")


def _parent_key(key: str) -> str | None:
    if re.fullmatch(r"r[56]_.*_from_soup_ep\d", key) or "from_r4" in key:
        return ANCHOR_KEY
    if re.fullmatch(r"r[56]_.*_from_restem_ep\d", key):
        return "r4_rest_em_wc_ep2"
    return None


def _load(path: str) -> dict[str, Any] | None:
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def _stat(report: dict[str, Any], key: str) -> dict[str, Any] | None:
    agg = report.get("aggregate", {}).get(key)
    if not isinstance(agg, dict) or agg.get("mean") is None:
        return None
    return {"mean": agg["mean"], "std": agg.get("std"), "values": agg.get("values")}


def _strict(report: dict[str, Any], scenes: dict[str, ComicScene]) -> dict[str, Any]:
    """Recompute the complete-output check and SFX slot/overlap counts from saved per-scene items."""
    total = complete = sfx_slots = sfx_filled = sfx_low_overlap = 0
    for samples in (report.get("samples") or {}).values():
        for sample in samples:
            score = sample.get("score") or {}
            items = score.get("items") or []
            if not items:
                continue
            total += 1
            if is_complete_output(scenes[sample["scene_id"]], sample.get("final_text")):
                complete += 1
            for item in items:
                if item.get("kind") != "sfx":
                    continue
                sfx_slots += 1
                hyp = (item.get("text_en") or "").strip()
                if not hyp:
                    continue
                sfx_filled += 1
                if "near_zero_reference_similarity" in item.get("adequacy_errors", []):
                    sfx_low_overlap += 1
    return {
        "complete": complete,
        "total": total,
        "sfx_slots": sfx_slots,
        "sfx_filled": sfx_filled,
        "sfx_low_overlap": sfx_low_overlap,
        "overlap_rule": "saved near_zero_reference_similarity flag (similarity < 0.02)",
    }


def _arm(key: str, dirpath: str) -> dict[str, Any] | None:
    held = _load(os.path.join(dirpath, "eval.json"))
    fresh = _load(os.path.join(dirpath, "fresh_eval.json"))
    gencap = _load(os.path.join(dirpath, "general_cap.json"))
    if held is None or fresh is None or gencap is None:
        return None
    composite = _stat(held, "comicloc_score")
    if composite is None:
        return None
    metrics = {
        k: {"mean": v["mean"], "std": v.get("std")}
        for k in SUB_METRICS
        if (v := _stat(held, k)) is not None
    }
    return {
        "key": key,
        "label": _label(key),
        "parent": _parent_key(key),
        "model": held.get("model"),
        "seeds": held.get("seeds"),
        "n_scenes": held.get("n_scenes"),
        "eval_sha256": (held.get("eval_sha256") or "")[:12],
        "held": composite,
        "fresh": {**(_stat(fresh, "comicloc_score") or {}), "n_scenes": fresh.get("n_scenes")},
        "metrics": metrics,
        "gencap": {"mean": gencap.get("primary_mean"), "n_items": gencap.get("n_items")},
        "dir": os.path.relpath(dirpath, ROOT),
    }


def _wc_audit(path: str) -> dict[str, Any] | None:
    audit = _load(path)
    if not audit:
        return None
    models = audit.get("models") or {}
    return {
        "source": os.path.relpath(path, ROOT),
        "generated_at": audit.get("generated_at"),
        "n_scenes": (audit.get("sample") or {}).get("n_scenes"),
        "eval_seed": (audit.get("sample") or {}).get("eval_seed"),
        "policy_id_prefix": (audit.get("policy") or {}).get("policy_id_prefix"),
        "order": (audit.get("progression") or {}).get("order") or list(models),
        "models": {
            label: {
                "pass_rate": m.get("pass_rate_counting_empty_as_fail"),
                "flag_rate": m.get("flag_rate"),
                "n": m.get("n"),
                "empty_answers": m.get("empty_answers"),
                "per_language": {
                    lang: (m.get("per_language") or {}).get(lang, {}).get("flag_rate") for lang in ("ko", "zh", "ja")
                },
            }
            for label, m in models.items()
        },
        "coverage": audit.get("coverage"),
    }


def _frontier_fresh() -> list[dict[str, Any]]:
    refs = []
    for path in sorted(glob.glob(os.path.join(ROOT, "data", "frontier_ref_*_fresh.json"))):
        d = _load(path)
        if not d or d.get("primary_mean") is None:
            continue
        refs.append(
            {
                "model": d.get("model"),
                "mean": d.get("primary_mean"),
                "n_scenes": d.get("n_scenes"),
                "seeds": d.get("seeds"),
                "keyless": d.get("keyless"),
                "source": os.path.relpath(path, ROOT),
            }
        )
    return refs


def main() -> None:
    with open(EVAL_SCENES) as fh:
        scenes = {scene.scene_id: scene for scene in (ComicScene.from_dict(json.loads(line)) for line in fh)}
    arms: dict[str, dict[str, Any]] = {}
    rounds: list[dict[str, Any]] = []
    for round_id, roots in ROUND_ROOTS:
        group = {"id": round_id, "arms": [], "skipped": [], **RECIPES.get(round_id, {})}
        for root in roots:
            base = root if os.path.isabs(root) else os.path.join(ROOT, root)
            if not os.path.isdir(base):
                continue
            for dirpath in sorted(glob.glob(os.path.join(base, "*/"))):
                key = os.path.basename(dirpath.rstrip("/"))
                missing = [f for f in REQUIRED if not os.path.isfile(os.path.join(dirpath, f))]
                if missing:
                    group["skipped"].append({"dir": os.path.relpath(dirpath, ROOT), "missing": missing})
                    continue
                if key in arms:  # repo copy wins over the /tmp staging copy
                    continue
                arm = _arm(key, dirpath)
                if arm is None:
                    group["skipped"].append({"dir": os.path.relpath(dirpath, ROOT), "missing": ["unparseable or incomplete reports"]})
                    continue
                arm["strict"] = _strict(_load(os.path.join(dirpath, "eval.json")) or {}, scenes)
                arms[key] = arm
                group["arms"].append(arm)
        group["arms"].sort(key=lambda a: -(a["held"]["mean"] or 0))
        rounds.append(group)

    anchor = arms.get(ANCHOR_KEY)
    for arm in arms.values():
        if anchor and arm["key"] != ANCHOR_KEY:
            held_seeds = [
                round((arm["held"].get("values") or [None])[i] - anchor["held"]["values"][i], 6)
                for i in range(min(len(arm["held"].get("values") or []), len(anchor["held"].get("values") or [])))
            ]
            arm["delta_vs_r4"] = {
                "held": round((arm["held"]["mean"] or 0) - (anchor["held"]["mean"] or 0), 6),
                "fresh": round((arm["fresh"].get("mean") or 0) - (anchor["fresh"].get("mean") or 0), 6),
                "held_seeds": held_seeds,
            }

    pair_counts = {}
    for round_id, rel in _PAIR_MANIFESTS.items():
        manifest = _load(os.path.join(ROOT, rel))
        if manifest:
            pair_counts[round_id] = {"total_pairs": manifest.get("total_pairs"), "pair_types": manifest.get("pair_types"), "source": rel}

    late = [a for g in rounds if g["id"] in ("R5", "R6") for a in g["arms"]]
    best_late = max(late, key=lambda a: a["held"]["mean"] or 0) if late else None

    out = {
        "generated_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(timespec="seconds"),
        "generator": "demo_artifacts/build_rounds.py",
        "anchor": anchor
        and {
            "key": anchor["key"],
            "label": anchor["label"],
            "held": anchor["held"],
            "fresh": anchor["fresh"],
            "strict": anchor["strict"],
            "gencap": anchor["gencap"],
        },
        "rounds": rounds,
        "pair_counts": pair_counts,
        "frontier_fresh": _frontier_fresh(),
        "wc_audit_r4": _wc_audit(WC_AUDIT_R4),
        "best_late_arm": best_late and {"key": best_late["key"], "label": best_late["label"], "held": best_late["held"], "fresh": best_late["fresh"], "strict": best_late["strict"]},
        "notes": [
            "Complete-output count: right scene, exactly the expected dialogue and SFX IDs, nonempty text for each and no trimmed text longer than its budget. It measures editing workload imperfectly; it does not verify translation quality or rendered geometry.",
            "chrF++ and the SFX overlap flag measure text overlap with the human reference. A reasonable effect that shares little spelling with the reference is still flagged for review; the flag is not a quality verdict.",
            "Frontier fresh references ran once (seed 42) with API keys through the same harness. They are diagnostic ceilings, not leaderboard entries, and a ratio near 100% on 25 scenes is not evidence of parity.",
            "The held-out set has seven episodes and was reused for model selection, so differences under ~1 seed std are exploratory.",
        ],
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=False)
        fh.write("\n")

    n_complete = sum(len(g["arms"]) for g in rounds)
    per_round = ", ".join(f"{g['id']}={len(g['arms'])}" for g in rounds)
    n_skipped = sum(len(g["skipped"]) for g in rounds)
    print(f"rounds.json: {n_complete} complete arms ({per_round}), {n_skipped} skipped -> {os.path.relpath(OUT_JSON, ROOT)}")


if __name__ == "__main__":
    main()
