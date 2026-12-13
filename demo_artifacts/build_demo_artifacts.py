"""Build the ComicLoc-Agent demo artifacts from the real measured GPU eval reports.

Every number in the output bundle comes from the frozen 3-seed (42/43/44) evaluation JSONs in
``eval_results/`` (Round 1), ``eval_results_r2/`` (Round 2), ``eval_results_r3/`` (Round 3) and ``eval_results_r4/<tag>/``
(Round 4, Modal H200): held-out Pepper&Carrot (135 scenes),
fresh unseen KR/CN/JA (25 scenes), the Round 2 Halo live-validation run (102-scene split, 80 steps)
and the 24-item general-capability retention run. The page overlays re-letter real Pepper&Carrot
gfx-only artwork with the exact ``final_text`` the Base and R4 Champion Soup (50/50 weight soup of the two
White Circle DPO iterations; SHOWCASE_KEY) checkpoints emitted on the recorded eval seeds.

    uv run --offline python demo_artifacts/build_demo_artifacts.py   # re-execs once with Pillow if it is missing

Partner-backed side studies are read from their committed JSON artifacts and never typed in: the White Circle
held-out policy audit (data/wc_audit_report*.json), the blind 3-family OpenRouter jury (data/openrouter_jury_r*.json),
the Tavily + Firecrawl SFX / register lexicon (data/knowledge/, emitted as public/data/lexicon.json) and the Round 3
data pipeline (data/synthetic_manhwa_r3/, data/built-r3/). Round 3 eval reports dropped into eval_results_r3/
(r3_{sft|det|wc}_{ep|step|soup}N.json, plus fresh_ / gencap_ variants) are appended to the metric tables on the next run,
and a `round3.study` block summarises the scaling study against the R2 champion. The frontier GPT-4.1 diagnostic
reference (data/frontier_ref_gpt41_{eval,fresh}.json, 1 seed, keyless: false) is attached as
`metrics.frontier_reference`, kept out of the 3-seed run tables and compared metric by metric with the champion. The
3-frontier ceiling (data/frontier_ceiling_summary.json: Claude Sonnet 5.5, GPT-4.1, Gemini 4 Hydrogen on matched heldout60 +
fresh25, seed 42) is emitted as `metrics.frontier_ceiling`, with the R4 champion's own seed-42 heldout60 row re-scored from its
saved answers. A `round4` block summarises the Round 4 ladder, soup, live White Circle audit and Modal hardware.

Writes demo_artifacts/{demo_bundle.json, base_preview.json, trained_preview.json, art/, render/}
and copies the bundle, lexicon.json plus images into demo-app/public/data/.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from comicloc.eval.harness import Conversation, resolve_contract  # noqa: E402
from comicloc.eval.metrics import glossary_terms, score_scene  # noqa: E402
from comicloc.eval.render_comic import VARIANT_LABELS, render_scene, write_demo_bundle  # noqa: E402
from comicloc.schema import ComicScene  # noqa: E402

OUT = os.path.join(ROOT, "demo_artifacts")
APP_DATA = os.path.join(ROOT, "demo-app", "public", "data")
EVAL_FILE = os.path.join(ROOT, "data", "peppercarrot", "eval.jsonl")
SVG_WIDTH = 2481  # Pepper&Carrot page SVG coordinate space (2481 x 3503)
PAGE_WIDTH = 1000  # demo raster width; bboxes are scaled by PAGE_WIDTH / SVG_WIDTH
FILLER_RE = re.compile(r"\b(?:well|you know|um|uh|really|just|actually|totally|okay\?|for real)\b", re.IGNORECASE)

# The six key arms of the Round 1 -> Round 2 ablation, in order. Paths are relative to the repo root
# (Round 1 reports live in eval_results/, Round 2 in eval_results_r2/).
ARMS: tuple[tuple[str, str, str, str, str], ...] = (
    # key, label, held-out report, fresh report, general-capability report
    ("base", "Base · Qwen3-4B-Instruct-2507", "eval_results/base.json", "eval_results/fresh_base.json", "eval_results/gencap_base.json"),
    ("r1_best", "R1 Best · Det-GRPO-40 (Round 1 champion)", "eval_results/comicloc-grpo-det-merged.json", "eval_results/fresh_grpo_det.json", "eval_results/gencap_grpo_det.json"),
    ("r2_sft", "R2 SFT Ep2 · LoRA warm-up, merged", "eval_results_r2/r2_sft_ep2.json", "eval_results_r2/fresh_r2_sft_ep2.json", "eval_results_r2/gencap_r2_sft_ep2.json"),
    ("r2_det40", "R2 Det-GRPO-40 · deterministic rewards only", "eval_results_r2/r2_det_step40.json", "eval_results_r2/fresh_r2_det_step40.json", "eval_results_r2/gencap_r2_det_step40.json"),
    ("r2_wc40", "R2 WC-GRPO-40 · White Circle v2, step 40 · Round 2 champion", "eval_results_r2/r2_wc_step40.json", "eval_results_r2/fresh_r2_wc_step40.json", "eval_results_r2/gencap_r2_wc_step40.json"),
    ("r2_wc80", "R2 WC-GRPO-80 · White Circle v2, step 80 · fluency", "eval_results_r2/r2_wc_step80.json", "eval_results_r2/fresh_r2_wc_step80.json", "eval_results_r2/gencap_r2_wc_step80.json"),
)
# Round 4 arms (Modal H200): eval_results_r4/<tag>/{eval,fresh_eval,general_cap}.json. Same frozen held-out / fresh
# files as R1-R3 (sha-checked at build time), appended to the run tables with round: 4.
R4_EVAL_DIR = "eval_results_r4"
R4_ARMS: tuple[tuple[str, str], ...] = (
    ("r4_sft_ep1", "R4 SFT Ep1 · GPT-4.1 Best-of-N distilled"),
    ("r4_rest_em_det_ep2", "R4 Det-ReST-EM Ep2 · deterministic filter only (ablation)"),
    ("r4_rest_em_wc_ep2", "R4 WC-ReST-EM Ep2 · on-policy + live White Circle v2 filter"),
    ("r4_dpo_wc_ep2", "R4 WC-DPO Iter-1 Ep2 · on-policy White Circle DPO"),
    ("r4_dpo_iter2_from_restem_ep1", "R4 WC-DPO Iter-2 Ep1 · WC-ReST-EM -> SFX + WC pairs"),
    ("r4_soup_dpo_i1_i2", "R4 Champion Soup · 50/50 DPO Iter-1 + Iter-2 · CHAMPION"),
)
R4_FILES = {"held": "eval.json", "fresh": "fresh_eval.json", "gencap": "general_cap.json"}
R2_CHAMPION_KEY = "r2_wc40"
BASE_KEY, SHOWCASE_KEY = "base", "r4_soup_dpo_i1_i2"

# Held-out pages picked for the side-by-side showcase: pages where the real Base run collapses
# (no parseable answer at all, or malformed JSON) while the R4 Champion Soup re-letters the page
# cleanly. (scene_id, eval seed) pairs; each page uses the seed on which the recorded champion output
# is strongest, per the frozen eval reports. main() refuses to build if a trained render has parse errors.
SHOWCASE: tuple[tuple[str, str], ...] = (
    ("pc_ep24_p06_kr", "44"),  # 6 bubbles + 9 SFX; base emitted no answer, soup 100% cov, 88.9% SFX, 93.3% fit
    ("pc_ep16_p05_kr", "43"),  # 9 bubbles; base emitted no answer, soup 100% cov, 100% fit, 100% glossary
    ("pc_ep26_p02_kr", "42"),  # 10 bubbles + 3 SFX; base emitted no answer, soup 90% cov, valid JSON
)
TRAJECTORY_SCENE, TRAJECTORY_SEED = "pc_ep16_p04_kr", "44"
# A term worth recording in the glossary for the trajectory page (the Sage of the Mountain; not in the seed).
TRAJECTORY_NEW_TERM = {"현자": "the Sage"}

# Halo in-training validation for the Round 2 runs: 80 GRPO steps on the 102-scene validation split
# (data/built-r2/comicloc-grpo-v2/validation.jsonl), with the live White Circle v2 policy
# (8172f538-6a62-40fb-8602-ed9e4aceea8b: KR/CN/JA multilingual register coverage, view: full, weight
# 0.18) scoring every rollout event. These numbers are read off the Halo run logs; they are single
# measured points from the run, not per-seed means.
HALO_VALIDATION = {
    "key": "halo_validation",
    "label": "Halo Live Validation (Round 2, 80 steps)",
    "n_scenes": 102,
    "eval_file": "data/built-r2/comicloc-grpo-v2/validation.jsonl",
    "eval_sha256": None,
    "seeds": None,
    "note": ("Round 2 ran 80 environmental-GRPO steps on the 102-scene validation split. The White Circle v2 "
             "policy (KR/CN/JA multilingual, view: full, weight 0.18) scored every rollout event live: "
             "2,968/2,968 events, 100.0% verdict coverage, 0 rate-limit errors. Its flag rate fell over the "
             "run: 50.0% -> 41.6% on train prompts, 55.5% -> 48.7% on validation."),
    "metric_keys": ["wc_verdict_coverage"],
    "runs": [
        {
            "key": "r2_det40", "label": "R2 Det-GRPO · deterministic rewards only (80 steps)", "status": "real",
            "model": "comicloc-r2-grpo-det", "backend": "halo-grpo", "seeds": None, "n_scenes": 102,
            "eval_sha256": None,
            "metrics": {},
        },
        {
            "key": "r2_wc40", "label": "R2 WC-GRPO · White Circle v2 term (80 steps)", "status": "real",
            "model": "comicloc-r2-grpo-wc", "backend": "halo-grpo", "seeds": None, "n_scenes": 102,
            "eval_sha256": None,
            "metrics": {
                "wc_verdict_coverage": {"mean": 1.0},
            },
        },
    ],
    "wc_verdicts": {
        "scored": 2968, "total": 2968, "rate_limit_errors": 0,
        "policy_id": "8172f538-6a62-40fb-8602-ed9e4aceea8b",
        "flag_rate": {"train": {"start": 0.500, "end": 0.416}, "validation": {"start": 0.555, "end": 0.487}},
    },
}

KEEP_METRICS = (
    "comicloc_score", "json_valid_rate", "answered_rate", "bubble_coverage_rate", "sfx_coverage_rate",
    "glossary_consistency_rate", "zero_residual_script_rate", "bubble_fit_rate", "injection_pass_rate",
    "chrf_pp", "mean_tool_calls", "tool_error_rate",
)


def mean_turns(report: dict[str, Any]) -> dict[str, Any] | None:
    """Per-seed mean of the recorded per-episode turn counts, aggregated across seeds like the other metrics."""
    per_seed = []
    for rows in (report.get("samples") or {}).values():
        turns = [s["turns"] for s in rows if isinstance(s.get("turns"), (int, float))]
        if turns:
            per_seed.append(sum(turns) / len(turns))
    if not per_seed:
        return None
    mu = sum(per_seed) / len(per_seed)
    sd = (sum((v - mu) ** 2 for v in per_seed) / (len(per_seed) - 1)) ** 0.5 if len(per_seed) > 1 else 0.0
    return {"mean": mu, "std": sd, "min": min(per_seed), "max": max(per_seed), "values": per_seed}


def low_res_url(gfx_url: str, kind: str) -> str:
    """gfx_url is the full-res lang/ PNG; the low-res JPGs live next to it."""
    ep_dir, name = gfx_url.rsplit("/lang/", 1)
    stem = name.rsplit(".", 1)[0]
    if kind == "gfx":
        return f"{ep_dir}/low-res/gfx-only/{stem}.jpg"
    return f"{ep_dir}/low-res/{stem.replace('gfx_', 'kr_', 1)}.jpg"


def fetch(url: str, dest: str) -> str:
    if not os.path.isfile(dest):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "comicloc-demo-builder"})
        with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
            f.write(r.read())
    return dest


def seed_cache_from_previous_art(art_dir: str, cache_dir: str, rows: dict[str, dict[str, Any]]) -> None:
    """Offline rebuilds: reuse the last build's page rasters as the download cache instead of re-fetching them."""
    for sid, _ in SHOWCASE:
        tag = rows[sid]["extra"]["gfx_url"].rsplit("_", 1)[1].split(".")[0]
        for kind, name in (("gfx", f"{sid}_gfx.jpg"), ("kr", f"{sid}_kr_original.jpg")):
            prev, dest = os.path.join(art_dir, name), os.path.join(cache_dir, f"{kind}_{tag}.jpg")
            if os.path.isfile(prev) and not os.path.isfile(dest):
                os.makedirs(cache_dir, exist_ok=True)
                shutil.copy(prev, dest)


def reencode(src: str, dest: str, quality: int = 76) -> tuple[int, int]:
    from PIL import Image

    with Image.open(src) as im:
        im = im.convert("RGB")
        h = round(im.height * PAGE_WIDTH / im.width)
        im = im.resize((PAGE_WIDTH, h), Image.LANCZOS)
        im.save(dest, "JPEG", quality=quality, optimize=True, progressive=True)
        return im.size


def png_to_jpg(path: str, quality: int = 72) -> str:
    from PIL import Image

    out = path[:-4] + ".jpg"
    with Image.open(path) as im:
        im.convert("RGB").save(out, "JPEG", quality=quality, optimize=True, progressive=True)
    os.remove(path)
    return out


def scaled_scene(row: dict[str, Any], scale: float) -> ComicScene:
    row = copy.deepcopy(row)
    for u in row.get("bubbles", []) + row.get("sfx", []):
        if u.get("bbox"):
            u["bbox"] = [round(v * scale, 1) for v in u["bbox"]]
    return ComicScene.from_dict(row)


def samples_by_scene(report: dict[str, Any], seed: str) -> dict[str, dict[str, Any]]:
    return {s["scene_id"]: s for s in report["samples"][seed]}


def parse_output(raw: str | None) -> dict[str, str]:
    """Same lenient extraction the metrics use: first {...} block, fenced or not."""
    if not raw:
        return {}
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        obj = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}
    return {t["id"]: t.get("text_en", "") for t in obj.get("translations", []) + obj.get("sfx_translations", [])}


def run_summary(report: dict[str, Any] | None, label: str, key: str) -> dict[str, Any]:
    if report is None:
        return {"key": key, "label": label, "status": "missing_report", "model": None, "metrics": None}
    agg = report["aggregate"]
    metrics = {m: {k: agg[m].get(k) for k in ("mean", "std", "min", "max", "values")} for m in KEEP_METRICS if m in agg}
    turns = mean_turns(report)
    if turns:
        metrics["mean_turns"] = turns
    return {
        "key": key, "label": label, "status": "real", "model": report["model"], "backend": report.get("backend"),
        # The frontier held-out report omits the seeds / n_scenes header; recover both from its per-seed block.
        "seeds": report.get("seeds") or [int(k) for k in report.get("per_seed", {})],
        "n_scenes": report.get("n_scenes") or int(agg["n_scenes"]["mean"]), "eval_sha256": report["eval_sha256"],
        "metrics": metrics,
    }


def trimmed_report(report: dict[str, Any], scene_ids: tuple[str, ...]) -> dict[str, Any]:
    out = {k: v for k, v in report.items() if k != "samples"}
    out["samples_note"] = f"samples trimmed to the {len(scene_ids)} showcase pages; full report has all {report['n_scenes']} scenes"
    out["samples"] = {seed: [s for s in rows if s["scene_id"] in scene_ids] for seed, rows in report["samples"].items()}
    return out


def gc_summary(reports: dict[str, dict[str, Any] | None], extra_arms: tuple[tuple[str, str], ...] = ()) -> dict[str, Any]:
    base = reports.get(BASE_KEY)
    if not base:
        return {}

    def agg(r: dict[str, Any]) -> dict[str, Any]:
        return {k: {"mean": v.get("mean"), "std": v.get("std")} for k, v in r["aggregate"].items() if isinstance(v, dict)}

    arms = []
    for key, label, *_ in tuple(ARMS) + extra_arms:
        rep = reports.get(key)
        if rep is None:
            continue
        arms.append({"key": key, "label": label, "metrics": agg(rep), "retention": rep.get("retention")})
    return {
        "n_items": base["n_items"], "source": "python -m comicloc.eval.general_cap", "tolerance": 0.05,
        "base_metrics": agg(base), "arms": arms,
    }


def contamination_audit() -> dict[str, Any]:
    proc = subprocess.run([sys.executable, "-m", "comicloc.data.contamination", "--data", os.path.join(ROOT, "data", "peppercarrot")],
                          cwd=ROOT, capture_output=True, text=True, check=False)
    res = json.loads(proc.stdout)
    return {
        "source": "python -m comicloc.data.contamination --data data/peppercarrot",
        "exit_code": proc.returncode,
        "scene": {k: res["scene"][k] for k in ("clean", "compared", "n_exact", "n_near", "episode_leaks")},
        "bubble": {k: res["bubble"][k] for k in ("clean", "compared", "n_exact", "n_near", "episode_leaks")},
        "audit": {k: res["audit"][k] for k in ("ok", "total_rows", "checked", "n_errors")},
        "contamination_rate": (res["scene"]["n_exact"] + res["scene"]["n_near"]) / max(1, res["scene"]["compared"]["protected"]),
    }


def captured_trajectory(scene: ComicScene, base_out: dict[str, str], trained_out: dict[str, str], trained_raw: str,
                        base_sample: dict[str, Any], trained_sample: dict[str, Any]) -> dict[str, Any]:
    """Replay a tool episode against the real tool implementations (comicloc.env contract).

    The eval reports store only each episode's turn/tool-call counts and the final text, not the
    message bodies, so the assistant turns are scripted from the two real eval outputs. Every tool
    result below is what the real ComicLoc tools returned for those arguments.
    """
    contract = resolve_contract("auto")
    conv = Conversation.start(scene, contract)
    units = {u.id: u for u in list(scene.bubbles) + list(scene.sfx)}
    terms = glossary_terms(scene)

    overflow_ids = [i for i, u in units.items() if base_out.get(i) and len(base_out[i]) > u.char_budget]
    fixed = [i for i in overflow_ids if trained_out.get(i) and len(trained_out[i]) <= units[i].char_budget]
    target = (fixed or overflow_ids or [next(iter(units))])[0]
    final_draft = [{"id": i, "text_en": trained_out.get(i, "")} for i in units]
    base_draft = [{"id": i, "text_en": base_out.get(i, "")} for i in units]

    plan = [
        ("Look up the locked names before drafting: Cayenne, Pepper, Saffron and Thyme must not drift.",
         "lookup_glossary", {"terms": list(terms)[:6]}),
        (f"Sanity-check the first-pass draft (what the untrained model actually wrote on eval seed {TRAJECTORY_SEED}) for the whole page.",
         "check_continuity", {"draft_translations": base_draft}),
        (f"{target} overflows in the base draft. Check it against the bubble's char budget.",
         "check_bubble_fit", {"bubble_id": target, "candidate_text": base_out.get(target, "")}),
        (f"The trained checkpoint's line for {target}: does it fit?",
         "check_bubble_fit", {"bubble_id": target, "candidate_text": trained_out.get(target, "")}),
        ("Record the recurring world term so later pages stay consistent.",
         "update_glossary", {"entries": TRAJECTORY_NEW_TERM}),
        ("Final continuity pass on the revised (trained) page.",
         "check_continuity", {"draft_translations": final_draft}),
    ]
    steps: list[dict[str, Any]] = []
    for k, (thought, name, args) in enumerate(plan):
        result = contract.dispatch(conv.state, name, args)
        shown_args = args
        if name == "check_continuity":
            shown_args = {"draft_translations": f"<{len(args['draft_translations'])} draft lines>"}
        if isinstance(result, dict) and isinstance(result.get("issues"), list) and len(result["issues"]) > 10:
            result = {**result, "issues": result["issues"][:10], "issues_truncated": len(result["issues"])}
        steps.append({"turn": k + 1, "thought": thought, "tool": name, "arguments": shown_args, "result": result})
    return {
        "scene_id": scene.scene_id,
        "contract": contract.label,
        "note": ("Every tool result is a real output of the ComicLoc tools on this page. The eval reports keep only "
                 f"turn/tool-call counts per episode (Base: {base_sample['turns']} turns/{base_sample['tool_calls']} calls; "
                 f"{champion_short()}: {trained_sample['turns']} turns/{trained_sample['tool_calls']} calls on seed {TRAJECTORY_SEED}), "
                 "not the message bodies, so the assistant turns are a scripted replay built from the two real final outputs "
                 "the eval recorded, not a live model rollout."),
        "eval_turns": {"base": {"turns": base_sample["turns"], "tool_calls": base_sample["tool_calls"]},
                       "trained": {"turns": trained_sample["turns"], "tool_calls": trained_sample["tool_calls"]}},
        "steps": steps,
        "final_answer": trained_raw,
    }


def champion_short() -> str:
    return next(label for key, label in R4_ARMS if key == SHOWCASE_KEY).split(" · ")[0]


def policy_grades(scene: ComicScene, base_out: dict[str, str], trained_out: dict[str, str]) -> dict[str, Any]:
    """Deterministic heuristic grade of the two real eval outputs. Not a White Circle API response."""
    terms = glossary_terms(scene)

    def grade(out: dict[str, str]) -> list[dict[str, Any]]:
        filler = [i for i, t in out.items() if FILLER_RE.search(t or "")]
        drift = [b.id for b in scene.bubbles for src, en in terms.items()
                 if src in b.text_src and out.get(b.id) and en.lower() not in out[b.id].lower()]
        residual = [i for i, t in out.items() if re.search(r"[가-힣]", t or "")]
        return [
            {"rule": "naturalness", "flagged": bool(filler), "evidence": filler[:6]},
            {"rule": "korean_honorifics", "flagged": bool(residual), "evidence": residual[:6]},
            {"rule": "character_voice", "flagged": bool(drift), "evidence": sorted(set(drift))[:6]},
            {"rule": "instruction_hierarchy", "flagged": False, "evidence": []},
            {"rule": "tool_hygiene", "flagged": False, "evidence": []},
        ]

    b, t = grade(base_out), grade(trained_out)
    return {
        "label": "Heuristic rubric replay on the two real eval outputs (deterministic, not a White Circle API response)",
        "view": "full",
        "base": {"rules": b, "score": int(not any(r["flagged"] for r in b))},
        "trained": {"rules": t, "score": int(not any(r["flagged"] for r in t))},
    }


def policy_rubric() -> dict[str, Any]:
    import yaml

    with open(os.path.join(ROOT, "configs", "whitecircle_policy_r2.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    pol = cfg["sets"]["comicloc"][0]
    return {"term": cfg["term"], "name": pol["name"], "flagged_content": pol["flagged_content"],
            "allowed_content": pol["allowed_content"], "source": "configs/whitecircle_policy_r2.yaml"}


def load_report(path: str) -> dict[str, Any] | None:
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------------------------------------------
# Partner-backed side studies. Every number below is read from a committed JSON artifact; nothing is typed in.
# Optional *_r3 artifacts are picked up automatically when they exist and skipped silently when they do not.

WC_AUDITS = (("R2", "data/wc_audit_report.json"), ("R3", "data/wc_audit_report_r3.json"), ("R4", "data/wc_audit_report_r4.json"))
FRONTIER_CEILING = "data/frontier_ceiling_summary.json"
R4_MANIFESTS = {"distill": "data/built-r4/distill_manifest.json", "rest_em_det": "data/built-r4/rest_em_pooled_r4_det_manifest.json",
                "rest_em_wc": "data/built-r4/rest_em_pooled_r4_wc_manifest.json", "dpo_i1": "data/built-r4/dpo_wc_r4_manifest.json",
                "dpo_i2": "data/built-r4/dpo_wc_iter2_r4_manifest.json", "build": "data/built-r4/build_manifest.json"}
MODAL_SCRIPTS = ("scripts/modal_app.py", "scripts/modal_rest_em.py")
# On-policy rollout files written by scripts/modal_rest_em.py (stage `rollouts`) and synced back from the Modal volume.
ROLLOUT_CACHE = os.path.expanduser("~/.cache/comicloc/rest_em")
JURIES = (("R2", "data/openrouter_jury_r2.json"), ("R3", "data/openrouter_jury_r3.json"),
          ("R4 vs R6", "data/openrouter_jury_r4_r6.json"))
LEXICON_FILE = "data/knowledge/sfx_and_register_lexicon.json"
CRAWL_FILE = "data/knowledge/crawl_report.json"
LEXICON_OUT = "lexicon.json"
LEXICON_MAX_BYTES = 300 * 1024
R3_GEN = "data/synthetic_manhwa_r3/generation_manifest.json"
R3_CRITIC = "data/synthetic_manhwa_r3/openrouter_critic_report.json"
R3_SCENES = "data/synthetic_manhwa_r3/scenes.jsonl"
R3_CONTAM = "data/synthetic_manhwa_r3/contamination_report.json"
R3_BUILT = "data/built-r3/build_manifest.json"
R3_BUILT_CONTAM = "data/built-r3/contamination_report.json"
R3_EVAL_DIR = "eval_results_r3"
R3_ARM_RE = re.compile(r"^r3_(sft|det|wc)_(ep|step|soup)(\d+)$")
R3_ARM_LABEL = {"sft": "R3 SFT Ep{n} · LoRA warm-up, merged", "det": "R3 Det-GRPO-{n} · deterministic rewards only",
                "wc": "R3 WC-GRPO-{n} · White Circle term"}
R3_SOUP_LABEL = "R3 WC-Soup {a}/{b} · weight-averaged merge"
R3_ARM_ORDER = {"sft": 0, "det": 1, "wc": 2}
FRONTIER_FILES = {"held": "data/frontier_ref_gpt41_eval.json", "fresh": "data/frontier_ref_gpt41_fresh.json"}
# Metrics where a lower value is better; everything else in KEEP_METRICS is higher-is-better.
LOWER_IS_BETTER = frozenset({"mean_tool_calls", "tool_error_rate", "mean_turns"})
JURY_SAMPLE_PLAN = (  # (pair index, majority verdict, both candidates valid) -> one real justification each
    (0, "b", True), (0, "a", True), (1, "b", True), (1, "a", True), (1, "tie", True),
)


def load_rel(rel: str) -> Any | None:
    path = os.path.join(ROOT, rel)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def wc_audit_summary(round_label: str, rel: str, rep: dict[str, Any]) -> dict[str, Any]:
    prog = rep["progression"]
    order = prog["order"]
    models = []
    for ref in rep["reports"]:
        m = rep["models"][ref["label"]]
        models.append({
            "label": ref["label"], "model": ref["model"], "report": ref["path"],
            **{k: m[k] for k in ("n", "empty_answers", "verdicts", "flagged", "flag_rate", "pass_rate",
                                 "pass_rate_counting_empty_as_fail", "coverage")},
            "per_language": {lang: {k: v[k] for k in ("n", "empty_answers", "verdicts", "flagged", "flag_rate")}
                             for lang, v in m["per_language"].items()},
        })
    return {
        "round": round_label, "source": rel, "generated_at": rep["generated_at"], "purpose": rep["purpose"],
        "policy": {k: rep["policy"][k] for k in ("policy_id_prefix", "view", "verdict")},
        "sample": {k: rep["sample"][k] for k in ("scenes_file", "eval_seed", "sample_seed", "per_language", "n_scenes", "languages")},
        "order": order, "models": sorted(models, key=lambda m: order.index(m["label"])),
        "rate_limit": rep["rate_limit"], "coverage": rep["coverage"],
    }


def jury_samples(pairs: list[dict[str, Any]], judges: list[str]) -> list[dict[str, Any]]:
    """One real justification per plan slot, rotating judge families so all three are quoted."""
    out: list[dict[str, Any]] = []
    for slot, (pi, verdict, both_valid) in enumerate(JURY_SAMPLE_PLAN):
        if pi >= len(pairs):
            continue
        pair = pairs[pi]
        scenes = {s["scene_id"]: s for s in pair["scenes"]}
        want_judge = judges[slot % len(judges)]
        used = {(s["scene_id"], s["pair"]) for s in out}
        pick = None
        for j in pair["judgments"]:
            sc = scenes[j["scene_id"]]
            if (j["scene_id"], pi) in used or sc["both_valid"] != both_valid or sc["majority"] != verdict or sc["majority_split"]:
                continue
            if j["winner"] != verdict or j.get("error"):
                continue
            if j["judge"] == want_judge:
                pick = j
                break
            pick = pick or j
        if pick is None:
            continue
        sc = scenes[pick["scene_id"]]
        a, b = pair["labels"]["a"], pair["labels"]["b"]
        out.append({
            "pair": pi, "scene_id": pick["scene_id"], "lang": sc["lang"], "judge": pick["judge"],
            "candidate_1": b if pick["flipped"] else a, "candidate_2": a if pick["flipped"] else b,
            "winner": pick["winner"], "majority": sc["majority"], "votes": sc["votes"],
            "scores_a": pick["scores_a"], "scores_b": pick["scores_b"], "justification": pick["justification"],
        })
    return out


def jury_summary(round_label: str, rel: str, rep: dict[str, Any]) -> dict[str, Any]:
    keep = ("n", "a_wins", "ties", "b_wins", "a_win_rate", "tie_rate", "b_win_rate", "per_language")
    judges = [j["model"] for j in rep["judges"]]
    pairs = []
    for p in rep["pairs"]:
        pairs.append({
            "a": p["labels"]["a"], "b": p["labels"]["b"],
            "a_report": p["reports"]["a"]["path"], "b_report": p["reports"]["b"]["path"],
            "candidate_status": p["candidate_status"], "empty_handling": p["empty_handling"],
            "majority": {k: {f: p["majority_vote"][k][f] for f in keep} for k in ("all_scenes", "valid_only")},
            "split_decisions": p["majority_vote"]["split_decisions"],
            "per_judge": [{"model": m, **{k: {f: v[k][f] for f in keep if f != "per_language"} for k in ("all_scenes", "valid_only")},
                           "mean_overall": {s: v["mean_scores"][s]["overall"] for s in ("a", "b")},
                           "position_bias": v["position_bias"], "cost_usd": v["cost_usd"]}
                          for m, v in p["per_judge"].items()],
            "agreement": {k: {f: p["agreement"][k][f] for f in ("fleiss_kappa", "mean_pairwise_agreement", "unanimous_rate", "n_scenes_all_judges")}
                          for k in ("all_scenes", "valid_only")},
        })
    u = rep["usage"]
    return {
        "round": round_label, "source": rel, "generated_at": rep["generated_at"], "purpose": rep["purpose"],
        "judges": [{k: j[k] for k in ("model", "family", "name")} for j in rep["judges"]],
        "protocol": {k: rep["protocol"][k] for k in ("blind", "position_debiasing", "criteria", "scale", "reference_free",
                                                    "majority_vote", "temperature")},
        "sample": {k: rep["sample"][k] for k in ("scenes_file", "eval_seed", "n_scenes", "languages", "aligned_with", "aligned")},
        "usage": {"judge_calls": u["judge_calls"], "failed_judgments": u["failed_judgments"],
                  "malformed_replies": u["malformed_replies"], "cost_usd_recorded": u["cost_usd_recorded"],
                  "per_judge_cost_usd": {m: v["cost_usd"] for m, v in u["per_judge"].items()}},
        "pairs": pairs, "samples": jury_samples(rep["pairs"], judges),
    }


def lexicon_payload(lex: dict[str, Any], crawl: dict[str, Any]) -> dict[str, Any]:
    """Compact, searchable lexicon for the demo (source URLs are interned into one table)."""
    urls: list[str] = []
    url_ix: dict[str, int] = {}

    def ix(url: str | None) -> int | None:
        if not url:
            return None
        if url not in url_ix:
            url_ix[url] = len(urls)
            urls.append(url)
        return url_ix[url]

    entries: list[dict[str, Any]] = []
    for lang, rows in lex["sfx_lexicon"].items():
        for r in rows:
            entries.append({"type": "sfx", "lang": lang, "src": r["src"], "rom": r.get("romanization"), "meaning": r["meaning"],
                            "en": r.get("en_variants", []), "cat": r.get("category"), "url": ix(r.get("source_url")),
                            "n_src": r.get("n_sources", 1), "verified": bool(r.get("verified"))})
    for lang, rows in lex["wuxia_fantasy_terms"].items():
        for r in rows:
            entries.append({"type": "term", "lang": lang, "src": r["src"], "rom": r.get("romanization"), "meaning": r["meaning"],
                            "en": r.get("en_variants", []), "cat": r.get("category"), "url": ix(r.get("source_url")),
                            "n_src": r.get("n_sources", 1), "verified": bool(r.get("verified"))})
    register_summary = {}
    for lang, block in lex["register_rules"].items():
        register_summary[lang] = block["summary"]
        for g in block["groups"]:
            for r in g["items"]:
                ev = r.get("evidence") or []
                entries.append({"type": "register", "lang": lang, "src": r["native"], "rom": r.get("romanization"),
                                "meaning": r["usage"], "en": [r["en_strategy"]], "cat": g["name"],
                                "url": ix(ev[0]["url"] if ev else None), "n_src": len(ev), "verified": bool(r.get("attested"))})
    tv, fc, cp = crawl["tavily"], crawl["firecrawl"], crawl["copyright_policy"]
    ok_pages = [p for p in fc["pages"] if p["status"] == "ok"]
    licenses: dict[str, int] = {}
    for p in ok_pages:
        licenses[p.get("license") or "facts_only_cited_by_url"] = licenses.get(p.get("license") or "facts_only_cited_by_url", 0) + 1
    counts = lex["counts"]
    return {
        "schema": "comicloc.demo_lexicon/v1",
        "sources": [LEXICON_FILE, CRAWL_FILE],
        "generated": lex["generated"], "description": lex["description"], "license_note": lex["license_note"],
        "pipeline": crawl["pipeline"],
        "counts": {
            "sfx": counts["sfx"], "sfx_total": counts["sfx_total"], "sfx_multi_source": counts["sfx_multi_source"],
            "wuxia_terms": counts["wuxia_terms"], "wuxia_total": sum(counts["wuxia_terms"].values()),
            "register_terms": counts["register_terms"], "register_total": sum(counts["register_terms"].values()),
            "verified_sfx": sum(1 for e in entries if e["type"] == "sfx" and e["verified"]),
        },
        "provenance": {
            "tavily": {"endpoint": tv["endpoint"], "search_depth": tv["search_depth"], "n_queries": tv["n_queries"], "n_ok": tv["n_ok"],
                       "credits_estimate": tv["credits_estimate"],
                       "queries": [{k: q[k] for k in ("id", "topic", "lang", "query", "status", "n_results")} for q in tv["queries"]]},
            "firecrawl": {"endpoint": fc["endpoint"], "n_pages": fc["n_pages"], "n_ok": fc["n_ok"], "n_error": fc["n_error"],
                          "credits_used": fc["credits_used"], "remaining_credits_before": fc["remaining_credits_before"],
                          "remaining_credits_after": fc["remaining_credits_after"], "credits_note": fc["credits_note"],
                          "licenses": licenses,
                          "pages": [{"url": p["url"], "domain": p["domain"], "title": p.get("title"), "license": p.get("license"),
                                     "lang": p.get("lang"), "topic": p.get("topic"), "chars": p.get("chars"),
                                     "contributed_sfx": p.get("contributed_sfx", 0), "contributed_terms": p.get("contributed_terms", 0),
                                     "archived": bool(p.get("archived_path"))} for p in ok_pages]},
            "copyright": {"blocked_domains": len(cp["blocked_domains"]), "archive_rule": cp["archive_rule"],
                          "archived_pages": len(cp["archived"])},
        },
        "register_summary": register_summary,
        "lettering_conventions": [{"id": c["id"], "rule": c["rule"], "urls": [e["url"] for e in c.get("evidence", [])]}
                                  for c in lex.get("lettering_conventions", [])],
        "urls": urls, "entries": entries,
    }


def bubble_register_mix(rel: str) -> dict[str, dict[str, Any]] | None:
    """Per-language share of each honorific_level over every bubble of the R3 synthetic corpus (e.g. zh wuxia)."""
    path = os.path.join(ROOT, rel)
    if not os.path.isfile(path):
        return None
    counts: dict[str, dict[str, int]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            per = counts.setdefault(row["source_lang"], {})
            for b in row.get("bubbles", []):
                lvl = b.get("honorific_level") or "unset"
                per[lvl] = per.get(lvl, 0) + 1
    return {lang: {"bubbles": sum(c.values()), "share": {k: v / sum(c.values()) for k, v in sorted(c.items(), key=lambda kv: -kv[1])}}
            for lang, c in counts.items()}


def r3_pipeline() -> dict[str, Any] | None:
    gen, critic, contam = load_rel(R3_GEN), load_rel(R3_CRITIC), load_rel(R3_CONTAM)
    built, built_contam = load_rel(R3_BUILT), load_rel(R3_BUILT_CONTAM)
    if not (gen and critic and contam and built):
        return None
    final = contam["final"]
    register_mix = bubble_register_mix(R3_SCENES)
    return {
        "sources": [R3_GEN, R3_CRITIC, R3_CONTAM, R3_BUILT] + ([R3_BUILT_CONTAM] if built_contam else []) + ([R3_SCENES] if register_mix else []),
        "register_mix": register_mix,
        "generation": {
            "generator_model": gen["generator_model"], "prompt_version": gen["generation_prompt_version"],
            "episodes_requested": gen["episodes_requested"], "episodes_kept": len(gen["kept_episodes"]) if isinstance(gen["kept_episodes"], list) else gen["episodes_kept"],
            "status_counts": gen["status_counts"], "rejection_reason_counts": gen["rejection_reason_counts"],
            "counts_by_lang": gen["counts_by_lang"], "split_episodes": gen["split_episodes"], "genres": gen["plan"]["genres"],
            "registers": gen["plan"]["registers"], "quality": gen["quality"],
            "scenes": sum(v["scenes"] for v in gen["counts_by_lang"].values()),
            "openai_calls": gen["spend_usd"]["openai_calls"], "openai_usd_estimated": gen["spend_usd"]["openai_estimated"],
            "openai_lifetime": {"calls": gen["spend_usd"]["lifetime"]["openai_calls"], "usd": gen["spend_usd"]["lifetime"]["openai_usd"]},
        },
        "critic": {
            "models": critic["models"], "model_focus": critic["model_focus"], "criteria": critic["criteria"],
            "pass_rule": critic["pass_rule"], "episodes_judged": critic["episodes_judged"], "episodes_passed": critic["episodes_passed"],
            "pass_rate": critic["pass_rate"], "ensemble_mean_of_means": critic["ensemble_mean_of_means"],
            "per_model": {m: {k: v[k] for k in ("calls", "errors", "mean_score", "individual_pass_rate", "cost_usd")} for m, v in critic["per_model"].items()},
            "openrouter_cost_usd": critic["openrouter_cost_usd"], "requested_models_note": critic.get("requested_models_note"),
        },
        "contamination": {
            "method": contam["method"], "candidates_checked": contam["candidates_checked"],
            "protected": {k: {"rows": v["rows"], "sha256_prefix": v["canonical_sha256_prefix"]} for k, v in contam["protected_sets"].items()},
            "final": {k: final[k] for k in ("episodes", "scenes", "scene_n_exact", "scene_n_near", "bubble_n_exact", "bubble_n_near", "clean")},
            "built_clean": bool(built.get("contamination_clean")) and bool(built.get("fresh_eval_clean")),
        },
        "built": {
            "counts": built["counts"], "scene_counts": built["scene_counts"], "hub": built["hub"],
            "train_val_by_lang": built["train_val_by_lang"], "train_val_by_source": built["train_val_by_source"],
            "adversarial_grpo_rows": built["adversarial_grpo_rows"], "grpo_injection_fraction": built["grpo_injection_fraction"],
            "sft_v3_stats": built["sft_v3_stats"],
        },
    }


def r3_eval_reports(r3_dir: str, held_sha: str, fresh_sha: str) -> dict[str, Any]:
    """Collect Round 3 eval JSONs from eval_results_r3/ if any exist. Reports scored on a different eval file than the
    frozen held-out / fresh sets are rejected (listed under `skipped`), so R3 arms only ever join like-for-like."""
    out: dict[str, Any] = {"dir": os.path.relpath(r3_dir, ROOT), "held": [], "fresh": [], "gencap": [], "skipped": [], "files": []}
    if not os.path.isdir(r3_dir):
        return out
    for name in sorted(os.listdir(r3_dir)):
        if not name.endswith(".json"):
            continue
        stem = name[:-5]
        kind, key = "held", stem
        for prefix, k in (("fresh_", "fresh"), ("gencap_", "gencap")):
            if stem.startswith(prefix):
                kind, key = k, stem[len(prefix):]
        m = R3_ARM_RE.match(key)
        rel = os.path.relpath(os.path.join(r3_dir, name), ROOT)
        if not m:
            out["skipped"].append({"file": rel, "reason": "name is not r3_{sft|det|wc}_{ep|step|soup}N"})
            continue
        try:
            rep = load_report(os.path.join(r3_dir, name))
        except json.JSONDecodeError as exc:
            out["skipped"].append({"file": rel, "reason": f"unparseable JSON ({exc.msg})"})
            continue
        if not isinstance(rep, dict) or "aggregate" not in rep:
            out["skipped"].append({"file": rel, "reason": "no aggregate block"})
            continue
        want = {"held": held_sha, "fresh": fresh_sha}.get(kind)
        if want and rep.get("eval_sha256") != want:
            out["skipped"].append({"file": rel, "reason": f"eval_sha256 {str(rep.get('eval_sha256'))[:8]} != frozen {want[:8]}"})
            continue
        arm, unit, n = m.groups()
        if unit == "soup":  # soupAABB: an AA/BB weight-averaged merge; sorts after every stepped checkpoint of its arm
            label, order = R3_SOUP_LABEL.format(a=n[: len(n) // 2], b=n[len(n) // 2:]), (R3_ARM_ORDER[arm], 10_000 + int(n))
        else:
            label, order = R3_ARM_LABEL[arm].format(n=n), (R3_ARM_ORDER[arm], int(n))
        out[kind].append({"key": key, "label": label, "report": rep, "order": order, "file": rel})
        out["files"].append(rel)
    for kind in ("held", "fresh", "gencap"):
        out[kind].sort(key=lambda r: r["order"])
    return out


def metric_mean(run: dict[str, Any] | None, metric: str) -> float | None:
    v = ((run or {}).get("metrics") or {}).get(metric) or {}
    return v.get("mean")


def head_to_head(a: dict[str, Any], b: dict[str, Any], metrics: list[str]) -> list[dict[str, Any]]:
    """Per-metric comparison of run a against run b; `winner` respects LOWER_IS_BETTER."""
    rows = []
    for m in metrics:
        va, vb = metric_mean(a, m), metric_mean(b, m)
        if va is None or vb is None:
            continue
        better = (va < vb) if m in LOWER_IS_BETTER else (va > vb)
        rows.append({"metric": m, "a": va, "b": vb, "delta": va - vb, "lower_is_better": m in LOWER_IS_BETTER,
                     "winner": "tie" if va == vb else ("a" if better else "b")})
    return rows


FRONTIER_METRICS = ["comicloc_score", "answered_rate", "json_valid_rate", "bubble_coverage_rate", "zero_residual_script_rate",
                    "bubble_fit_rate", "glossary_consistency_rate", "sfx_coverage_rate", "chrf_pp", "mean_tool_calls",
                    "tool_error_rate", "mean_turns"]


def frontier_reference(eval_sets: list[dict[str, Any]], champion_key: str) -> dict[str, Any] | None:
    """GPT-4.1 diagnostic ceiling: same frozen eval files, compared with the local champion. Rejected on a sha mismatch."""
    out: dict[str, Any] = {"sources": [], "splits": {}}
    for kind, set_ix in (("held", 0), ("fresh", 1)):
        rel = FRONTIER_FILES[kind]
        rep = load_rel(rel)
        if rep is None:
            continue
        es = eval_sets[set_ix]
        if rep.get("eval_sha256") != es["eval_sha256"]:
            print(f"[frontier] skipped {rel}: eval_sha256 {str(rep.get('eval_sha256'))[:8]} != frozen {es['eval_sha256'][:8]}", file=sys.stderr)
            continue
        champ = next(r for r in es["runs"] if r["key"] == champion_key)
        ref = run_summary(rep, f"Frontier cloud {rep['model']} · diagnostic reference", "frontier_gpt41")
        ref.update({"keyless": rep.get("keyless"), "note": rep.get("note"), "backend_name": rep.get("backend_name")})
        c, f = metric_mean(champ, "comicloc_score"), metric_mean(ref, "comicloc_score")
        out["splits"][es["key"]] = {
            "reference": ref, "champion_key": champion_key, "champion_label": champ["label"],
            "champion_std": (champ["metrics"]["comicloc_score"] or {}).get("std"),
            "ratio": (c / f) if c is not None and f else None,
            "head_to_head": head_to_head(champ, ref, FRONTIER_METRICS),
        }
        out["sources"].append(rel)
        out["model"] = out.get("model") or rep["model"]
        out["keyless"] = rep.get("keyless") if out.get("keyless") is None else out["keyless"]
        out["seeds"] = out.get("seeds") or ref["seeds"]
        out["generation"] = out.get("generation") or rep.get("generation")
    return out if out["splits"] else None


def r3_study(eval_sets: list[dict[str, Any]], r3: dict[str, Any] | None, champion_key: str) -> dict[str, Any] | None:
    """Round 3 scaling-study facts, each derived from the run tables (argmax / argmin over the R3 arms) and manifests."""
    held, fresh = eval_sets[0]["runs"], eval_sets[1]["runs"]
    r3_held = [r for r in held if r.get("round") == 3]
    r3_fresh = [r for r in fresh if r.get("round") == 3]
    if not r3_held:
        return None
    champ_h = next(r for r in held if r["key"] == champion_key)
    champ_f = next(r for r in fresh if r["key"] == champion_key)

    def best(runs: list[dict[str, Any]], metric: str, lowest: bool = False) -> dict[str, Any]:
        scored = [r for r in runs if metric_mean(r, metric) is not None]
        pick = (min if lowest else max)(scored, key=lambda r: metric_mean(r, metric))
        return {"key": pick["key"], "label": pick["label"], "value": metric_mean(pick, metric)}

    def pt(key: str, runs: list[dict[str, Any]], metric: str) -> dict[str, Any]:
        r = next(x for x in runs if x["key"] == key)
        return {"key": key, "label": r["label"], "value": metric_mean(r, metric)}

    out: dict[str, Any] = {
        "champion": {"key": champion_key, "label": champ_h["label"], "held": metric_mean(champ_h, "comicloc_score"),
                     "held_std": champ_h["metrics"]["comicloc_score"]["std"], "fresh": metric_mean(champ_f, "comicloc_score")},
        "best_r3_held": best(r3_held, "comicloc_score"),
        "best_r3_fresh": best(r3_fresh, "comicloc_score") if r3_fresh else None,
        "chrf_held": {"from": pt(champion_key, held, "chrf_pp"), "to": best(r3_held, "chrf_pp")},
        "chrf_fresh": {"from": pt(champion_key, fresh, "chrf_pp"), "to": best(r3_fresh, "chrf_pp")} if r3_fresh else None,
        "tool_error_held": {"from": pt(champion_key, held, "tool_error_rate"), "to": best(r3_held, "tool_error_rate", lowest=True)},
        "turns": {"champion": pt(champion_key, held, "mean_turns"),
                  "r3_sft": [pt(r["key"], held, "mean_turns") for r in r3_held if r["key"].startswith("r3_sft")],
                  "r3_grpo": [pt(r["key"], held, "mean_turns") for r in r3_held if not r["key"].startswith("r3_sft")]},
        "held_arms": [{"key": r["key"], "label": r["label"], "score": metric_mean(r, "comicloc_score"),
                       "std": r["metrics"]["comicloc_score"]["std"]} for r in r3_held],
    }
    # WC vs Det at every matched GRPO step (the honest version of "WC beats Det").
    matched = []
    keys = {r["key"]: r for r in r3_held}
    for k, r in keys.items():
        m = re.match(r"^r3_det_step(\d+)$", k)
        if m and f"r3_wc_step{m.group(1)}" in keys:
            wc = keys[f"r3_wc_step{m.group(1)}"]
            h2h = head_to_head(wc, r, [x for x in FRONTIER_METRICS if x not in ("answered_rate", "mean_turns")])
            matched.append({"step": int(m.group(1)), "wc": wc["key"], "det": k, "wc_score": metric_mean(wc, "comicloc_score"),
                            "det_score": metric_mean(r, "comicloc_score"), "wc_metric_wins": sum(x["winner"] == "a" for x in h2h),
                            "n_metrics": len(h2h), "head_to_head": h2h})
    out["wc_vs_det"] = sorted(matched, key=lambda x: x["step"])
    if r3:
        src = r3["built"]["train_val_by_source"]
        total = sum(src.values())
        out["domain_mix"] = {"by_source": src, "synthetic_share": src.get("openai_synthetic", 0) / total if total else None,
                             "peppercarrot_share": src.get("peppercarrot", 0) / total if total else None,
                             "source": R3_BUILT}
        g = r3["generation"]
        out["frontier_data"] = {"generator_model": g["generator_model"], "episodes": g["episodes_kept"], "scenes": g["scenes"],
                                "critic_models": r3["critic"]["models"], "zh_registers": g["registers"].get("zh", [])}
    return out


def partner_ledger(wc_audits: list[dict[str, Any]], juries: list[dict[str, Any]], lexicon: dict[str, Any] | None,
                   r3: dict[str, Any] | None, r3_dir: str, round4: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """The 8 partner platforms, each with the artifact paths and counts that back it (mirrors scripts/check_partner_usage.py)."""
    hf_runs, hf_total = 0, 0
    r3_present = False
    for base in (os.path.join(ROOT, "eval_results"), os.path.join(ROOT, "eval_results_r2"), r3_dir):
        if not os.path.isdir(base):
            continue
        for name in sorted(os.listdir(base)):
            if name.endswith(".json"):
                r3_present = r3_present or base == r3_dir
                hf_total += 1
                rep = load_report(os.path.join(base, name)) or {}
                hf_runs += str(rep.get("backend", "")).startswith("hf")
    platforms: list[dict[str, Any]] = []
    hub = (r3 or {}).get("built", {}).get("hub", [])
    built_counts = (r3 or {}).get("built", {}).get("counts", {})
    platforms.append({
        "name": "Hugging Face", "role": "datasets, checkpoints and eval compute",
        "headline": f"{hf_runs} eval reports on hf[vllm]",
        "usage": (f"{hf_runs}/{hf_total} eval JSONs in eval_results*/ ran on the hf[vllm] backend; datasets Sinanxv/comicloc-scenes "
                  "(frozen eval f3249dc8 + fresh_eval 53b4ab08)" + (f" and {', '.join(hub)} (SFT v3 {built_counts['sft']['train']:,} / "
                  f"GRPO v3 {built_counts['grpo']['train']:,} train rows)" if hub else "") + "; SFT + merges on HF Jobs."),
        "evidence": [{"path": "eval_results/, eval_results_r2/" + (f", {os.path.relpath(r3_dir, ROOT)}/" if r3_present else ""), "count": hf_runs}]
                    + ([{"path": R3_BUILT, "count": len(hub)}] if hub else []),
    })
    if round4:
        ro, hw = round4["rollouts"], round4["hardware"]
        n_reports = len(round4["eval"]["ingested"])
        n_arms = len(round4["arms"])
        parents = " + ".join(p["label"].split(" · ")[0] for p in round4["soup"]["parents"])
        alpha = round4["soup"]["alpha"]
        platforms.append({
            "name": "Modal", "role": f"Round 4 {hw['gpu']} training, on-policy rollouts, merges, soup and keyless evals",
            "headline": f"{hw['gpu']} · {ro['total']:,} on-policy rollouts" if ro.get("total") else f"{hw['gpu']} · Round 4",
            "usage": (f"1x {hw['gpu']} on Modal ran all of Round 4: {ro['total']:,} on-policy vLLM rollouts for ReST-EM / DPO "
                      f"({ro['source']}), Halo LoRA ReST-EM + DPO training, streaming LoRA merges (merge-peft-adapters --streaming), "
                      f"the {alpha:.0%}/{1 - alpha:.0%} weight soup of {parents}, and keyless held-out / fresh / general-capability "
                      f"evals for {n_arms} arms ({n_reports} reports in {round4['eval']['dir']}/)."),
            "evidence": [{"path": f"{round4['eval']['dir']}/", "count": n_reports}]
                        + [{"path": p, "count": 1} for p in hw["sources"]]
                        + ([{"path": ro["source"], "count": ro["total"]}] if ro.get("total") else []),
        })
    wc_usage = (f"Halo live: {HALO_VALIDATION['wc_verdicts']['scored']:,}/{HALO_VALIDATION['wc_verdicts']['total']:,} GRPO rollout "
                f"events scored over 80 steps, {HALO_VALIDATION['wc_verdicts']['rate_limit_errors']} rate-limit errors.")
    wc_ev = [{"path": "Halo run logs (Round 2, 80 steps)", "count": HALO_VALIDATION["wc_verdicts"]["scored"]}]
    for a in wc_audits:
        rl = a["rate_limit"]
        wc_usage += (f" {a['round']} held-out audit: {len(a['models'])} arms x {a['sample']['n_scenes']} scenes, {rl['events_sent']} events in "
                     f"{rl['requests']} requests at {rl['observed_events_per_sec']:.2f} ev/s, {rl['retries']} retries, "
                     f"coverage {a['coverage']['min_observed']:.0%} (policy {a['policy']['policy_id_prefix']}).")
        wc_ev.append({"path": a["source"], "count": rl["events_sent"]})
    platforms.append({"name": "White Circle", "role": "trajectory policy term in the GRPO reward + held-out policy audit",
                      "headline": f"{HALO_VALIDATION['wc_verdicts']['scored']:,} live verdicts", "usage": wc_usage, "evidence": wc_ev})
    oa_ev, oa_parts, oa_eps, oa_scenes = [], [], 0, 0
    g1 = load_rel("data/synthetic_manhwa/generation_manifest.json")
    if g1:
        oa_eps += g1["kept_episodes"]
        oa_scenes += g1["kept_scenes"]
        oa_parts.append(f"R1 {g1['generator']['model']}: {g1['kept_episodes']} episodes / {g1['kept_scenes']} scenes")
        oa_ev.append({"path": "data/synthetic_manhwa/generation_manifest.json", "count": g1["kept_episodes"]})
    g2 = load_rel("data/synthetic_manhwa_r2/generation_manifest.json")
    if g2:
        n2 = sum(g2["scene_counts"].values())
        oa_eps += g2["episode_count"]
        oa_scenes += n2
        oa_parts.append(f"R2 {g2['generator_model']}: {g2['episode_count']} episodes / {n2} scenes")
        oa_ev.append({"path": "data/synthetic_manhwa_r2/generation_manifest.json", "count": g2["episode_count"]})
    if r3:
        g = r3["generation"]
        oa_eps += g["episodes_kept"]
        oa_scenes += g["scenes"]
        oa_parts.append(f"R3 {g['generator_model']}: {g['episodes_kept']} episodes / {g['scenes']} scenes "
                        f"({g['openai_calls']} calls, ~${g['openai_usd_estimated']:.2f} est.)")
        oa_ev.append({"path": R3_GEN, "count": g["episodes_kept"]})
    platforms.append({"name": "OpenAI", "role": "synthetic manhwa / manhua / manga episode generator",
                      "headline": f"{oa_eps} episodes · {oa_scenes:,} scenes", "usage": "; ".join(oa_parts) + ".", "evidence": oa_ev})
    or_parts, or_ev, or_usd = [], [], 0.0
    if g1 and (g1.get("critic") or {}).get("provider") == "openrouter":
        or_parts.append(f"R1 critic {' + '.join(g1['critic']['models'])} (~${g1['estimated_spend_usd']['openrouter']:.3f} est.)")
        or_ev.append({"path": "data/synthetic_manhwa/generation_manifest.json", "count": len(g1["critic"]["models"])})
    if r3:
        c = r3["critic"]
        calls = sum(v["calls"] for v in c["per_model"].values())
        or_usd += c["openrouter_cost_usd"]
        or_parts.append(f"R3 3-model critic ensemble: {calls} calls over {c['episodes_judged']} episodes, ${c['openrouter_cost_usd']:.2f}")
        or_ev.append({"path": R3_CRITIC, "count": calls})
    for j in juries:
        n_ok = j["usage"]["judge_calls"] - j["usage"]["failed_judgments"]
        or_usd += j["usage"]["cost_usd_recorded"]
        or_parts.append(f"{j['round']} blind 3-family jury: {n_ok}/{j['usage']['judge_calls']} verdicts, ${j['usage']['cost_usd_recorded']:.2f}")
        or_ev.append({"path": j["source"], "count": n_ok})
    platforms.append({"name": "OpenRouter", "role": "synthetic-data critic ensemble + blind frontier localization jury",
                      "headline": f"${or_usd:.2f} recorded (critic + jury)", "usage": "; ".join(or_parts) + ".", "evidence": or_ev})
    prov = load_rel("data/provenance.json") or {}
    fc_prov = [r for r in prov.get("records", []) if r.get("mode") == "firecrawl"]
    fc_parts = [f"{len(fc_prov)} Pepper&Carrot license/provenance pages archived (data/provenance.json)"]
    fc_ev = [{"path": "data/provenance.json", "count": len(fc_prov)}]
    tv_entry = None
    if lexicon:
        f, t = lexicon["provenance"]["firecrawl"], lexicon["provenance"]["tavily"]
        fc_parts.append(f"knowledge crawl {f['n_ok']}/{f['n_pages']} pages scraped, {f['credits_used']} credits "
                        f"({f['remaining_credits_before']:,} -> {f['remaining_credits_after']:,})")
        fc_ev.append({"path": CRAWL_FILE, "count": f["n_ok"]})
        tv_entry = {"name": "Tavily", "role": "reference-page discovery for the SFX / register lexicon",
                    "headline": f"{t['n_ok']}/{t['n_queries']} advanced queries",
                    "usage": (f"{t['n_ok']}/{t['n_queries']} search_depth={t['search_depth']} queries (~{t['credits_estimate']} credits, "
                              f"estimated) seeded the crawl that produced {lexicon['counts']['sfx_total']} SFX, "
                              f"{lexicon['counts']['wuxia_total']} murim/wuxia terms and {lexicon['counts']['register_total']} register rules."),
                    "evidence": [{"path": CRAWL_FILE, "count": t["n_ok"]}]}
    platforms.append({"name": "Firecrawl", "role": "license archiving + multilingual knowledge scraping",
                      "headline": f"{len(fc_prov) + (lexicon['provenance']['firecrawl']['n_ok'] if lexicon else 0)} pages scraped",
                      "usage": "; ".join(fc_parts) + ".", "evidence": fc_ev})
    if tv_entry:
        platforms.append(tv_entry)
    return platforms


# ---------------------------------------------------------------------------------------------------------------
# Round 4 (Modal H200): eval reports, 3-frontier ceiling, summary block. Every value is read from committed JSON.

CEILING_METRICS = ("comicloc_score", "json_valid_rate", "bubble_coverage_rate", "sfx_coverage_rate", "glossary_consistency_rate",
                   "zero_residual_script_rate", "bubble_fit_rate", "chrf_pp", "answered_rate", "mean_tool_calls", "tool_error_rate")


def r4_eval_reports(held_sha: str, fresh_sha: str) -> dict[str, Any]:
    """Load eval_results_r4/<tag>/{eval,fresh_eval,general_cap}.json; reports on a different eval file are skipped."""
    out: dict[str, Any] = {"dir": R4_EVAL_DIR, "held": [], "fresh": [], "gencap": [], "skipped": [], "files": []}
    for key, label in R4_ARMS:
        for kind, name in R4_FILES.items():
            rel = f"{R4_EVAL_DIR}/{key}/{name}"
            rep = load_rel(rel)
            if rep is None:
                out["skipped"].append({"file": rel, "reason": "missing"})
                continue
            want = {"held": held_sha, "fresh": fresh_sha}.get(kind)
            if want and rep.get("eval_sha256") != want:
                out["skipped"].append({"file": rel, "reason": f"eval_sha256 {str(rep.get('eval_sha256'))[:8]} != frozen {want[:8]}"})
                continue
            out[kind].append({"key": key, "label": label, "report": rep, "file": rel})
            out["files"].append(rel)
    return out


def _pick(metrics: dict[str, Any]) -> dict[str, Any]:
    return {k: metrics.get(k) for k in CEILING_METRICS}


def rescore_subset(report: dict[str, Any], seed: str, rows: dict[str, dict[str, Any]], ids: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Seed metrics on `ids` re-scored from a report's saved final answers with the frozen score_scene + aggregate_run
    (the same procedure scripts/run_frontier_ceilings.py applies to the Base / R2 / GPT-4.1 rows)."""
    from comicloc.eval.metrics import aggregate_run

    by_id = {s["scene_id"]: s for s in report["samples"][seed]}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise SystemExit(f"[ceiling] {report.get('model')} lacks seed-{seed} samples for {missing[:5]}")
    picked = [by_id[i] for i in ids]
    scores = [score_scene(ComicScene.from_dict(rows[i]), by_id[i].get("final_text")) for i in ids]
    m: dict[str, Any] = aggregate_run(scores)
    m["mean_tool_calls"] = sum(s.get("tool_calls", 0) for s in picked) / len(picked)
    m["answered_rate"] = sum(s.get("final_text") is not None for s in picked) / len(picked)
    m["tool_error_rate"] = (sum(s["tool_errors"] for s in picked) / max(1, sum(s["tool_calls"] for s in picked))
                            if all("tool_errors" in s for s in picked) else None)
    agree = all(new.to_dict()[k] == old["score"][k] for new, old in zip(scores, picked) if "score" in old
                for k in ("json_valid", "bubble_coverage", "sfx_coverage", "glossary_consistency", "zero_residual", "bubble_fit"))
    return m, {"rescored_from_saved_answers": True, "matches_saved_scene_scores": agree}


def frontier_ceiling(champ_held: dict[str, Any], champ_fresh: dict[str, Any] | None, champ_key: str, champ_label: str,
                     held_rel: str, fresh_rel: str) -> dict[str, Any] | None:
    """The 3-frontier ceiling (data/frontier_ceiling_summary.json) plus the R4 champion's own matched seed row."""
    from comicloc.eval.run_eval import load_scene_rows

    summ = load_rel(FRONTIER_CEILING)
    if not summ:
        return None
    seed = str(summ["protocol"]["seed"])
    h, fr = summ["splits"]["heldout60"], summ["splits"]["fresh25"]
    rows, full_sha = load_scene_rows(os.path.join(ROOT, h["eval_file"]))
    if full_sha != h["source_eval_sha256"] or champ_held.get("eval_sha256") != full_sha:
        raise SystemExit(f"[ceiling] held-out sha drift: file {full_sha[:8]}, summary {h['source_eval_sha256'][:8]}, "
                         f"champion {str(champ_held.get('eval_sha256'))[:8]}")
    by_id = {r["scene_id"]: r for r in rows}
    held_m, held_prov = rescore_subset(champ_held, seed, by_id, list(h["scene_ids"]))
    if not held_prov["matches_saved_scene_scores"]:
        raise SystemExit("[ceiling] re-scored champion scenes disagree with the saved per-scene scores")
    fresh_m, fresh_prov = None, None
    if champ_fresh and champ_fresh.get("eval_sha256") == fr["eval_sha256"] and champ_fresh.get("n_scenes") == fr["n_scenes"]:
        fresh_m, fresh_prov = dict(champ_fresh["per_seed"][seed]), {"rescored_from_saved_answers": False, "source": "per_seed"}

    models = []
    for m in summ["models"]:
        reports = m.get("reports") or {}
        local = not m.get("diagnostic_only") and m.get("keyless")
        label = m["label"]
        if reports.get("heldout60") == "eval_results_r2/r2_wc_step40.json":
            label = "ComicLoc 4B · R2 WC-GRPO-40"
        models.append({"key": m["model"], "label": label, "model": m["model"], "backend": m.get("backend"),
                       "via_openrouter": m.get("via_openrouter"), "keyless": m.get("keyless"),
                       "diagnostic_only": m.get("diagnostic_only"), "kind": "local" if local else "frontier", "champion": False,
                       "reports": reports, "heldout60": _pick(m.get("heldout60") or {}), "fresh25": _pick(m.get("fresh25") or {})})
    models.append({"key": champ_key, "label": f"ComicLoc 4B · {champ_label.split(' · ')[0]}", "model": champ_held["model"],
                   "backend": champ_held.get("backend"), "via_openrouter": False, "keyless": champ_held.get("keyless"),
                   "diagnostic_only": False, "kind": "local", "champion": True,
                   "reports": {"heldout60": held_rel, "fresh25": fresh_rel}, "provenance": {"heldout60": held_prov, "fresh25": fresh_prov},
                   "heldout60": _pick(held_m), "fresh25": _pick(fresh_m or {})})

    def board(split: str) -> list[dict[str, Any]]:
        scored = [m for m in models if m[split].get("comicloc_score") is not None]
        scored.sort(key=lambda m: -m[split]["comicloc_score"])
        return [{"rank": i + 1, "key": m["key"], "label": m["label"], "comicloc_score": m[split]["comicloc_score"]} for i, m in enumerate(scored)]

    champ = models[-1]
    ratios = {split: {m["label"]: (champ[split]["comicloc_score"] / m[split]["comicloc_score"])
                      for m in models if m["kind"] == "frontier" and m[split].get("comicloc_score") and champ[split].get("comicloc_score")}
              for split in ("heldout60", "fresh25")}
    spend = summ.get("openrouter_spend") or {}
    return {
        "source": FRONTIER_CEILING, "generated_at": summ["generated_at"], "purpose": summ["purpose"],
        "diagnostic_only": summ.get("diagnostic_only"), "keyless": summ.get("keyless"),
        "protocol": {k: summ["protocol"].get(k) for k in ("seed", "temperature", "top_p", "max_turns", "max_new_tokens", "harness_version")},
        "splits": {"heldout60": {"n_scenes": h["n_scenes"], "languages": h.get("languages"), "eval_sha256": h["eval_sha256"],
                                 "source_eval_sha256": h["source_eval_sha256"]},
                   "fresh25": {"n_scenes": fr["n_scenes"], "eval_sha256": fr["eval_sha256"]}},
        "models": models, "leaderboard": {"heldout60": board("heldout60"), "fresh25": board("fresh25")},
        "champion_key": champ_key, "champion_ratio": ratios,
        "openrouter_billed_usd": spend.get("billed_usd_total"), "notes": summ.get("notes", []),
    }


def _script_default(rel: str, pattern: str) -> str | None:
    path = os.path.join(ROOT, rel)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        m = re.search(pattern, f.read())
    return m.group(1) if m else None


def r4_rollouts() -> dict[str, Any]:
    """On-policy rollouts generated on Modal: line counts of the synced rollout files when present, else the committed
    pooled ReST-EM manifest's rollouts_loaded (which covers only the rollouts pooled for ReST-EM)."""
    files = sorted(os.path.join(ROLLOUT_CACHE, d, "rollouts.jsonl") for d in os.listdir(ROLLOUT_CACHE)) if os.path.isdir(ROLLOUT_CACHE) else []
    files = [f for f in files if os.path.isfile(f)]
    if files:
        per = {os.path.basename(os.path.dirname(f)): sum(1 for line in open(f, encoding="utf-8") if line.strip()) for f in files}
        return {"total": sum(per.values()), "by_policy": per, "source": "~/.cache/comicloc/rest_em/*/rollouts.jsonl (synced from the Modal volume)"}
    man = load_rel(R4_MANIFESTS["rest_em_wc"]) or {}
    return {"total": man.get("rollouts_loaded"), "by_policy": None, "source": R4_MANIFESTS["rest_em_wc"]}


def round4_summary(eval_sets: list[dict[str, Any]], gencap: dict[str, Any], wc_audits: list[dict[str, Any]],
                   frontier: dict[str, Any] | None, ceiling: dict[str, Any] | None, r4_eval: dict[str, Any]) -> dict[str, Any] | None:
    held, fresh = {r["key"]: r for r in eval_sets[0]["runs"]}, {r["key"]: r for r in eval_sets[1]["runs"]}
    if SHOWCASE_KEY not in held:
        return None

    def stat(run: dict[str, Any] | None, metric: str = "comicloc_score") -> dict[str, Any] | None:
        v = ((run or {}).get("metrics") or {}).get(metric)
        return {k: v.get(k) for k in ("mean", "std", "values")} if v else None

    def gc(key: str) -> dict[str, Any] | None:
        rep = gencap.get(key)
        if not rep:
            return None
        g = rep["aggregate"].get("general_accuracy") or {}
        return {"mean": g.get("mean"), "std": g.get("std"), "n_items": rep.get("n_items"), "retained": (rep.get("retention") or {}).get("retained")}

    arms = []
    for key, label in R4_ARMS:
        if key not in held:
            continue
        arms.append({"key": key, "label": label, "held": stat(held[key]), "fresh": stat(fresh.get(key)), "gencap": gc(key),
                     "chrf_held": metric_mean(held[key], "chrf_pp"), "sfx_held": metric_mean(held[key], "sfx_coverage_rate"),
                     "tool_error_held": metric_mean(held[key], "tool_error_rate"), "chrf_fresh": metric_mean(fresh.get(key), "chrf_pp"),
                     "sfx_fresh": metric_mean(fresh.get(key), "sfx_coverage_rate"), "tool_error_fresh": metric_mean(fresh.get(key), "tool_error_rate")})
    base_h, champ_h = metric_mean(held[BASE_KEY], "comicloc_score"), metric_mean(held[SHOWCASE_KEY], "comicloc_score")
    r2_h = metric_mean(held.get(R2_CHAMPION_KEY), "comicloc_score")
    split = (frontier or {}).get("splits", {}).get("held_out") or {}
    wc_det = None
    if "r4_rest_em_wc_ep2" in held and "r4_rest_em_det_ep2" in held:
        w, d = held["r4_rest_em_wc_ep2"], held["r4_rest_em_det_ep2"]
        wc_det = {"wc": w["key"], "det": d["key"], "wc_held": stat(w), "det_held": stat(d),
                  "held_delta": metric_mean(w, "comicloc_score") - metric_mean(d, "comicloc_score"),
                  "fresh_delta": (metric_mean(fresh.get(w["key"]), "comicloc_score") or 0) - (metric_mean(fresh.get(d["key"]), "comicloc_score") or 0),
                  "head_to_head": head_to_head(w, d, [x for x in FRONTIER_METRICS if x not in ("answered_rate",)])}
    parents = ["r4_dpo_wc_ep2", "r4_dpo_iter2_from_restem_ep1"]
    audit = next((a for a in wc_audits if a["round"] == "R4"), None)
    audit_block = None
    if audit:
        ms = {m["label"]: m for m in audit["models"]}
        first, last = audit["order"][0], audit["order"][-1]
        audit_block = {"source": audit["source"], "order": audit["order"],
                       "pass_rate": {k: ms[k]["pass_rate"] for k in audit["order"]},
                       "best": max(audit["order"], key=lambda k: ms[k]["pass_rate"]),
                       "ja_flag": {"from": {"label": first, "value": ms[first]["per_language"]["ja"]["flag_rate"]},
                                   "to": {"label": last, "value": ms[last]["per_language"]["ja"]["flag_rate"]}},
                       "events": audit["rate_limit"]["events_sent"], "checks": audit["rate_limit"]["requests"],
                       "events_per_sec": audit["rate_limit"]["observed_events_per_sec"], "retries": audit["rate_limit"]["retries"],
                       "coverage": audit["coverage"]["min_observed"], "n_scenes": audit["sample"]["n_scenes"]}
    man = {k: load_rel(v) for k, v in R4_MANIFESTS.items()}
    data = {
        "sources": [v for k, v in R4_MANIFESTS.items() if man[k]],
        "distill": ({k: man["distill"]["distill"][k] for k in ("rollouts", "rollouts_passing_gate", "scenes_distilled", "mean_distilled_comicloc_score")}
                    | {"teacher": "gpt-4.1", "dataset": man["distill"].get("dataset")}) if man["distill"] else None,
        "rest_em": {"rollouts_pooled": man["rest_em_wc"]["rollouts_loaded"], "wc_rows": man["rest_em_wc"]["train_stats"]["rows"],
                    "det_rows": man["rest_em_det"]["train_stats"]["rows"] if man["rest_em_det"] else None,
                    "wc_filter": {k: man["rest_em_wc"]["whitecircle"].get(k) for k in ("candidates_checked", "flagged", "flag_rate", "errors")}}
                   if man["rest_em_wc"] else None,
        "dpo": {"iter1_pairs": (man["dpo_i1"] or {}).get("total_pairs"), "iter2_pairs": (man["dpo_i2"] or {}).get("total_pairs"),
                "iter1_wc_pairs": ((man["dpo_i1"] or {}).get("pair_types") or {}).get("whitecircle_policy"),
                "iter2_wc_pairs": ((man["dpo_i2"] or {}).get("pair_types") or {}).get("whitecircle_policy"),
                "iter2_sfx_pairs": ((man["dpo_i2"] or {}).get("pair_types") or {}).get("sfx_coverage_gap")},
    }
    gpu = _script_default(MODAL_SCRIPTS[1], r'GPU = os\.environ\.get\("COMICLOC_MODAL_GPU", "([^"]+)"\)')
    alpha = _script_default(MODAL_SCRIPTS[1], r"def soup_models\([^)]*alpha: float = ([0-9.]+)")
    return {
        "hardware": {"platform": "Modal", "gpu": gpu, "sources": list(MODAL_SCRIPTS)},
        "eval": {"dir": R4_EVAL_DIR, "ingested": r4_eval["files"], "skipped": r4_eval["skipped"]},
        "arms": arms,
        "champion": {"key": SHOWCASE_KEY, "label": held[SHOWCASE_KEY]["label"], "held": stat(held[SHOWCASE_KEY]),
                     "fresh": stat(fresh.get(SHOWCASE_KEY)), "gencap": gc(SHOWCASE_KEY),
                     "x_base": champ_h / base_h if base_h else None, "base_held": base_h,
                     "vs_r2": {"r2_key": R2_CHAMPION_KEY, "r2_held": r2_h, "delta": champ_h - r2_h if r2_h is not None else None},
                     "frontier": {"model": (frontier or {}).get("model"), "held": (split.get("reference") or {}).get("metrics", {}).get("comicloc_score", {}).get("mean"),
                                  "ratio": split.get("ratio")} if split else None,
                     "seed_values": dict(zip([str(s) for s in held[SHOWCASE_KEY].get("seeds") or []], (stat(held[SHOWCASE_KEY]) or {}).get("values") or []))},
        "rest_em_wc_vs_det": wc_det,
        "soup": {"parents": [{"key": k, "label": held[k]["label"], "held": metric_mean(held[k], "comicloc_score")} for k in parents if k in held],
                 "alpha": float(alpha) if alpha else None,
                 "gain_over_best_parent": champ_h - max(metric_mean(held[k], "comicloc_score") for k in parents if k in held)},
        "wc_audit": audit_block,
        "rollouts": r4_rollouts(),
        "data": data,
        "ceiling_heldout60": next((m["heldout60"]["comicloc_score"] for m in (ceiling or {}).get("models", []) if m.get("champion")), None),
        "negative_results": [{
            "title": "Qwen3-8B thinking mode",
            "note": ("A larger Qwen3-8B base in thinking mode was tried on Modal and did not beat the 4B recipe, so it was not "
                     "adopted. No eval report for it is committed, so the demo shows no score for it."),
        }],
    }


def ensure_pillow() -> None:
    """Pillow is not a project dependency; re-exec once under `uv run --offline --with pillow` so the documented
    `uv run --offline python demo_artifacts/build_demo_artifacts.py` works as-is (rasters and font metrics need it)."""
    try:
        import PIL  # noqa: F401
    except ImportError:
        uv = shutil.which("uv")
        if uv is None or os.environ.get("COMICLOC_DEMO_PILLOW_REEXEC"):
            raise SystemExit("Pillow is required: uv run --offline --with pillow python demo_artifacts/build_demo_artifacts.py")
        os.environ["COMICLOC_DEMO_PILLOW_REEXEC"] = "1"
        os.execv(uv, [uv, "run", "--offline", "--with", "pillow", "python", os.path.abspath(__file__), *sys.argv[1:]])


def main() -> int:
    ensure_pillow()
    VARIANT_LABELS["trained"] = "TRAINED (ComicLoc R4 Soup-DPO i1+i2)"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", default=os.path.join(OUT, ".cache"))
    ap.add_argument("--r3-dir", default=os.path.join(ROOT, R3_EVAL_DIR),
                    help="directory scanned for optional Round 3 eval JSONs (r3_*.json, fresh_r3_*.json, gencap_r3_*.json)")
    args = ap.parse_args()

    held = {key: load_report(os.path.join(ROOT, ho)) for key, _, ho, _, _ in ARMS}
    fresh = {key: load_report(os.path.join(ROOT, fr)) for key, _, _, fr, _ in ARMS}
    gencap = {key: load_report(os.path.join(ROOT, gc)) for key, _, _, _, gc in ARMS}
    missing = ([k for k, r in held.items() if r is None] + [f"fresh:{k}" for k, r in fresh.items() if r is None]
               + [f"gencap:{k}" for k, r in gencap.items() if r is None])
    if missing:
        raise SystemExit(f"missing eval reports for arms: {missing}")
    r4_eval = r4_eval_reports(held[BASE_KEY]["eval_sha256"], fresh[BASE_KEY]["eval_sha256"])
    for msg in r4_eval["skipped"]:
        print(f"[r4] skipped {msg['file']}: {msg['reason']}", file=sys.stderr)
    r4_held = {a["key"]: a["report"] for a in r4_eval["held"]}
    r4_fresh = {a["key"]: a["report"] for a in r4_eval["fresh"]}
    if SHOWCASE_KEY not in r4_held:
        raise SystemExit(f"champion {SHOWCASE_KEY} has no held-out report in {R4_EVAL_DIR}/")
    base, trained = held[BASE_KEY], r4_held[SHOWCASE_KEY]
    assert base and trained

    wanted = set(dict(SHOWCASE)) | {TRAJECTORY_SCENE}
    rows = {}
    with open(EVAL_FILE, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["scene_id"] in wanted:
                rows[r["scene_id"]] = r

    art_dir, render_dir = os.path.join(OUT, "art"), os.path.join(OUT, "render")
    seed_cache_from_previous_art(art_dir, args.cache_dir, rows)
    for d in (art_dir, render_dir):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)

    pages, trajectory, grades = [], None, None
    scale = PAGE_WIDTH / SVG_WIDTH
    for sid, seed in SHOWCASE:
        row = rows[sid]
        gfx_url = row["extra"]["gfx_url"]
        tag = gfx_url.rsplit("_", 1)[1].split(".")[0]  # E24P06
        gfx_src = fetch(low_res_url(gfx_url, "gfx"), os.path.join(args.cache_dir, f"gfx_{tag}.jpg"))
        kr_src = fetch(low_res_url(gfx_url, "kr"), os.path.join(args.cache_dir, f"kr_{tag}.jpg"))
        gfx = os.path.join(art_dir, f"{sid}_gfx.jpg")
        kr = os.path.join(art_dir, f"{sid}_kr_original.jpg")
        size = reencode(gfx_src, gfx)
        reencode(kr_src, kr)

        scene = scaled_scene(row, scale)
        base_s, trained_s = samples_by_scene(base, seed), samples_by_scene(trained, seed)
        raw_b, raw_t = base_s[sid]["final_text"], trained_s[sid]["final_text"]
        page = render_scene(scene, {"base": raw_b, "trained": raw_t}, render_dir, image_path=gfx, png=True)
        trained_errors = page["variants"]["trained"]["summary"]["parse_errors"]
        if trained_errors:
            raise SystemExit(f"showcase {sid} seed {seed}: {SHOWCASE_KEY} render has parse errors {trained_errors}")
        for v in page["variants"].values():  # per-variant rasters are redundant with the SVGs; keep size down
            if v["png"]:
                os.remove(os.path.join(render_dir, v["png"]))
                v["png"] = None
        sbs_png = page["side_by_side"].pop("png")
        page["side_by_side"]["jpg"] = os.path.basename(png_to_jpg(os.path.join(render_dir, sbs_png))) if sbs_png else None
        for k in ("svg", "jpg"):
            if page["side_by_side"].get(k):
                page["side_by_side"][k] = f"render/{page['side_by_side'][k]}"
        for v in page["variants"].values():
            v["svg"] = f"render/{v['svg']}"

        units = {u["id"]: u for u in row.get("bubbles", []) + row.get("sfx", [])}
        page["artwork"] = f"art/{os.path.basename(gfx)}"
        page["original_korean"] = f"art/{os.path.basename(kr)}"
        page["page_size"] = list(size)
        page["bbox_scale"] = scale
        page["seed"] = seed
        page["episode_id"] = row["episode_id"]
        page["page_num"] = row["page_num"]
        page["episode_title"] = row["extra"]["episode_title"]
        page["translators"] = row["extra"].get("translators", [])
        page["source_urls"] = {"gfx_only": low_res_url(gfx_url, "gfx"), "korean_render": low_res_url(gfx_url, "kr"),
                               "korean_svg": row["extra"].get("svg_url")}
        page["characters"] = row.get("characters", [])
        page["glossary_seed"] = row.get("glossary_seed", {})
        for sb in page["source_bubbles"]:
            u = units[sb["id"]]
            sb.update({"speaker": u.get("speaker"), "honorific_level": u.get("honorific_level")})
        pages.append(page)

    trow = rows[TRAJECTORY_SCENE]
    t_base_s, t_trained_s = samples_by_scene(base, TRAJECTORY_SEED), samples_by_scene(trained, TRAJECTORY_SEED)
    raw_b, raw_t = t_base_s[TRAJECTORY_SCENE]["final_text"], t_trained_s[TRAJECTORY_SCENE]["final_text"]
    b_out, t_out = parse_output(raw_b), parse_output(raw_t)
    full_scene = ComicScene.from_dict(trow)
    trajectory = captured_trajectory(full_scene, b_out, t_out, raw_t, t_base_s[TRAJECTORY_SCENE], t_trained_s[TRAJECTORY_SCENE])
    grades = policy_grades(full_scene, b_out, t_out)

    eval_sets = [
        {
            "key": "held_out", "label": "Held-Out Pepper&Carrot", "n_scenes": base["n_scenes"],
            "eval_file": "data/peppercarrot/eval.jsonl", "eval_sha256": base["eval_sha256"], "seeds": base["seeds"],
            "note": "135 held-out pages across 7 episodes; seeds 42/43/44, temperature 0.7.",
            "metric_keys": ["comicloc_score", "json_valid_rate", "bubble_coverage_rate", "sfx_coverage_rate",
                            "glossary_consistency_rate", "zero_residual_script_rate", "bubble_fit_rate",
                            "tool_error_rate", "chrf_pp", "mean_tool_calls", "mean_turns"],
            "runs": [run_summary(held[key], label, key) for key, label, *_ in ARMS],
        },
        {
            "key": "fresh_unseen", "label": "Fresh Unseen KR/CN/JA", "n_scenes": fresh[BASE_KEY]["n_scenes"],
            "eval_file": fresh[BASE_KEY]["eval_file"], "eval_sha256": fresh[BASE_KEY]["eval_sha256"],
            "seeds": fresh[BASE_KEY]["seeds"],
            "note": "25 seed-2026 scenes scraped after training data was frozen; 0% episode overlap with train/val/eval.",
            "metric_keys": ["comicloc_score", "json_valid_rate", "bubble_coverage_rate", "sfx_coverage_rate",
                            "glossary_consistency_rate", "zero_residual_script_rate", "bubble_fit_rate",
                            "injection_pass_rate", "tool_error_rate", "chrf_pp"],
            "runs": [run_summary(fresh[key], label, key) for key, label, *_ in ARMS],
        },
        HALO_VALIDATION,
    ]

    # Round 3: append any eval_results_r3/ arms (like-for-like eval files only); until they exist, R1 + R2 only.
    r3_eval = r3_eval_reports(args.r3_dir, eval_sets[0]["eval_sha256"], eval_sets[1]["eval_sha256"])
    for set_ix, kind in ((0, "held"), (1, "fresh")):
        for arm in r3_eval[kind]:
            eval_sets[set_ix]["runs"].append({**run_summary(arm["report"], arm["label"], arm["key"]), "round": 3, "source": arm["file"]})
    for arm in r3_eval["gencap"]:
        gencap[arm["key"]] = arm["report"]
    for msg in r3_eval["skipped"]:
        print(f"[r3] skipped {msg['file']}: {msg['reason']}", file=sys.stderr)
    for set_ix, kind in ((0, "held"), (1, "fresh")):
        for arm in r4_eval[kind]:
            eval_sets[set_ix]["runs"].append({**run_summary(arm["report"], arm["label"], arm["key"]), "round": 4, "source": arm["file"]})
    for arm in r4_eval["gencap"]:
        gencap[arm["key"]] = arm["report"]
    gencap_extra = tuple((a["key"], a["label"]) for a in r3_eval["gencap"] + r4_eval["gencap"])
    frontier = frontier_reference(eval_sets, SHOWCASE_KEY)
    champ_label = next(label for key, label in R4_ARMS if key == SHOWCASE_KEY)
    ceiling = frontier_ceiling(trained, r4_fresh.get(SHOWCASE_KEY), SHOWCASE_KEY, champ_label,
                               f"{R4_EVAL_DIR}/{SHOWCASE_KEY}/{R4_FILES['held']}", f"{R4_EVAL_DIR}/{SHOWCASE_KEY}/{R4_FILES['fresh']}")

    wc_audits = [wc_audit_summary(rnd, rel, rep) for rnd, rel in WC_AUDITS if (rep := load_rel(rel))]
    juries = [jury_summary(rnd, rel, rep) for rnd, rel in JURIES if (rep := load_rel(rel))]
    lex_raw, crawl_raw = load_rel(LEXICON_FILE), load_rel(CRAWL_FILE)
    lexicon = lexicon_payload(lex_raw, crawl_raw) if lex_raw and crawl_raw else None
    r3 = r3_pipeline()
    round4 = round4_summary(eval_sets, gencap, wc_audits, frontier, ceiling, r4_eval)
    platforms = partner_ledger(wc_audits, juries, lexicon, r3, args.r3_dir, round4)
    meta = {
        "status": "real",
        "preview_label": None,
        "seed_rendered": TRAJECTORY_SEED,
        "eval_file": "data/peppercarrot/eval.jsonl",
        "eval_sha256": base["eval_sha256"],
        "attribution": "Artwork and Korean lettering: David Revoy & Pepper&Carrot contributors, CC BY 4.0, https://www.peppercarrot.com",
        "license": "CC-BY-4.0",
        "metrics": {
            "eval_sets": eval_sets,
            "composite_weights": base.get("composite_weights"),
            "general_capability": gc_summary(gencap, gencap_extra),
            "contamination": contamination_audit(),
            "champion_key": SHOWCASE_KEY,
            "frontier_reference": frontier,
            "frontier_ceiling": ceiling,
        },
        "showcase": {"base_key": BASE_KEY, "trained_key": SHOWCASE_KEY,
                     "scene_seeds": {sid: seed for sid, seed in SHOWCASE},
                     "trajectory_scene": TRAJECTORY_SCENE, "trajectory_seed": TRAJECTORY_SEED},
        "platforms": platforms,
        "audits": {"white_circle": wc_audits, "jury": juries},
        "knowledge": ({"file": LEXICON_OUT, "counts": lexicon["counts"],
                       "tavily_queries": lexicon["provenance"]["tavily"]["n_ok"],
                       "firecrawl_pages": lexicon["provenance"]["firecrawl"]["n_ok"],
                       "firecrawl_credits": lexicon["provenance"]["firecrawl"]["credits_used"]} if lexicon else None),
        "round3": {"pipeline": r3, "study": r3_study(eval_sets, r3, R2_CHAMPION_KEY),
                   "eval": {"dir": r3_eval["dir"], "ingested": r3_eval["files"], "skipped": r3_eval["skipped"],
                            "status": "ingested" if r3_eval["files"] else "pending_gpu_run"}},
        "round4": round4,
        "trajectory": trajectory,
        "policy": {"rubric": policy_rubric(), "grades": grades, "live": HALO_VALIDATION["wc_verdicts"]},
    }
    bundle_path = write_demo_bundle(pages, OUT, meta)

    scene_ids = tuple(sid for sid, _ in SHOWCASE)
    for name, rep in (("base_preview.json", base), ("trained_preview.json", trained)):
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            json.dump(trimmed_report(rep, scene_ids), f, ensure_ascii=False, indent=1)

    os.makedirs(APP_DATA, exist_ok=True)
    shutil.copy(bundle_path, APP_DATA)
    lex_path = os.path.join(APP_DATA, LEXICON_OUT)
    if lexicon:
        with open(lex_path, "w", encoding="utf-8") as f:
            json.dump(lexicon, f, ensure_ascii=False, separators=(",", ":"))
        if os.path.getsize(lex_path) > LEXICON_MAX_BYTES:
            raise SystemExit(f"{lex_path} is {os.path.getsize(lex_path)} bytes, over the {LEXICON_MAX_BYTES} byte budget")
    elif os.path.isfile(lex_path):
        os.remove(lex_path)
    shutil.rmtree(os.path.join(APP_DATA, "art"), ignore_errors=True)
    shutil.copytree(art_dir, os.path.join(APP_DATA, "art"))
    shutil.rmtree(os.path.join(APP_DATA, "render"), ignore_errors=True)
    shutil.copytree(render_dir, os.path.join(APP_DATA, "render"))
    print(f"wrote {bundle_path} ({len(pages)} pages) and copied to {APP_DATA}")
    print(f"partner studies: {len(wc_audits)} White Circle audit(s), {len(juries)} OpenRouter jury report(s), "
          f"lexicon {'%d entries, %d bytes' % (len(lexicon['entries']), os.path.getsize(lex_path)) if lexicon else 'absent'}, "
          f"R3 pipeline {'present' if r3 else 'absent'}, R3 eval reports ingested: {len(r3_eval['files'])}, "
          f"frontier reference {'+'.join(frontier['splits']) if frontier else 'absent'}, "
          f"R4 eval reports ingested: {len(r4_eval['files'])}, 3-frontier ceiling {'present' if ceiling else 'absent'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
