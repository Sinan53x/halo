#!/usr/bin/env python3
"""Read-only "Platforms Used" evidence ledger for ComicLoc-Agent.

For each partner/platform (Modal, Hugging Face, White Circle, OpenAI, OpenRouter, Firecrawl, Tavily, Lovable) this prints the
exact local artifact paths and counts that back, or fail to back, the claims in competition_draft/submission.yaml.

Guarantees:
- Read-only: writes nothing, makes no network calls, runs offline.
- Never opens `.env` and never prints secret values; only file paths, counts and submission-level fields.
- Missing optional R3/R4 artifacts are reported under `missing_optional`, not treated as errors.
- Modal is artifact-backed only by Round 4 eval reports whose base comparison lives under the Modal Volume eval root
  that scripts/modal_app.py declares (`OUT`/`EVAL_ROOT`, read as text; the module is never imported).

Usage (from the repo root):
    uv run --offline python scripts/check_partner_usage.py                  # JSON, then Markdown
    uv run --offline python scripts/check_partner_usage.py --format json
    uv run --offline python scripts/check_partner_usage.py --format markdown

Exit codes: 0 ledger printed; 2 a required artifact is missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

PLATFORMS = ("Modal", "Hugging Face", "White Circle", "OpenAI", "OpenRouter", "Firecrawl", "Tavily", "Lovable")

# submission.yaml partner_tracks slug -> platform name
TRACK_TO_PLATFORM = {"modal": "Modal", "openrouter": "OpenRouter", "firecrawl": "Firecrawl", "lovable": "Lovable", "white-circle": "White Circle"}

# Substrings that count as a claim when they appear under a top-level submission.yaml key.
CLAIM_KEYWORDS = {
    "Modal": ("Modal", "modal run"),
    "Hugging Face": ("Hugging Face", "huggingface.co", "hf://", "HF Jobs"),
    "White Circle": ("White Circle", "whitecircle"),
    "OpenAI": ("OpenAI",),
    "OpenRouter": ("OpenRouter",),
    "Firecrawl": ("Firecrawl",),
    "Tavily": ("Tavily",),
    "Lovable": ("Lovable",),
}

# Code-reference patterns (names of env vars, module names, hosts). Only file paths and match counts are reported.
CODE_PATTERNS = {
    "Modal": r"^\s*import modal\b|\bmodal\.(App|Image|Volume|Secret)\b|\bmodal run\b|MODAL_",
    "Hugging Face": r"huggingface\.co|hf://|HF_TOKEN|HF_NAMESPACE|huggingface_hub|HF Jobs|hf\[vllm\]",
    "White Circle": r"whitecircle|white[ _-]?circle|WHITECIRCLE_",
    "OpenAI": r"api\.openai\.com|OPENAI_API_KEY|OPENAI_MODEL|gpt-4\.1",
    "OpenRouter": r"openrouter\.ai|OPENROUTER_API_KEY|OpenRouter",
    "Firecrawl": r"[Ff]irecrawl|FIRECRAWL_API_KEY",
    "Tavily": r"[Tt]avily|TAVILY_API_KEY",
    "Lovable": r"[Ll]ovable",
}
# Only real code and configs count as code references. Prose (SPEC, competition_draft, docs, hf_space, demo-app/src text)
# describes usage; it does not evidence it, so it is excluded.
CODE_DIRS = ("comicloc", "scripts", "configs")
CODE_SUFFIXES = {".py", ".sh", ".yaml", ".yml", ".toml", ".json"}
SKIP_DIR_NAMES = {"__pycache__", "node_modules", ".venv", "dist", ".git", ".pytest_cache", ".ruff_cache"}
SELF_PATH = Path(__file__).resolve()

REQUIRED_ARTIFACTS = ("data/provenance.json", "competition_draft/submission.yaml")
OPTIONAL_ARTIFACTS = (
    "data/knowledge/crawl_report.json",
    "data/synthetic_manhwa_r3/openrouter_critic_report.json",
    "data/wc_audit_report.json",
    "data/wc_audit_report_r4.json",
    "data/frontier_ceiling_summary.json",
    "data/built-r4/distill_manifest.json",
    "data/built-r4/rest_em_pooled_r4_wc_manifest.json",
    "data/synthetic_manhwa/generation_manifest.json",
    "data/synthetic_manhwa_r2/generation_manifest.json",
)
EVAL_DIRS = ("eval_results", "eval_results_r2")
R4_EVAL_DIR = "eval_results_r4"
R4_REPORTS = ("eval.json", "fresh_eval.json", "general_cap.json")
MODAL_SCRIPTS = ("scripts/modal_app.py", "scripts/modal_rest_em.py")
ROW_KEYS = ("rows", "results", "pages", "records", "episodes", "items", "reports", "entries")


def modal_eval_root(root: Path) -> str | None:
    """`<OUT>/<EVAL_ROOT>/` as declared in scripts/modal_app.py, parsed from text (importing it needs `modal`)."""
    path = root / "scripts/modal_app.py"
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    out = re.search(r'^OUT = "([^"]+)"', text, flags=re.MULTILINE)
    eval_root = re.search(r'^EVAL_ROOT = "([^"]+)"', text, flags=re.MULTILINE)
    if not (out and eval_root):
        return None
    return f"{out.group(1).rstrip('/')}/{eval_root.group(1).strip('/')}/"


def row_count(obj: Any) -> int:
    """Rows in a report: the length of the first recognised list, a bare list, or 1 for a single report object."""
    if isinstance(obj, list):
        return len(obj)
    if isinstance(obj, dict):
        for key in ROW_KEYS:
            if isinstance(obj.get(key), list):
                return len(obj[key])
    return 1


class Ledger:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.tracks: set[str] = set()
        self.evidence: dict[str, list[dict[str, Any]]] = {p: [] for p in PLATFORMS}
        self.artifacts: list[dict[str, Any]] = []
        self.missing_required: list[str] = []
        self.missing_optional: list[str] = []
        self.notes: list[str] = []
        self.claims: dict[str, list[str]] = {p: [] for p in PLATFORMS}

    def add(self, platform: str, path: str, kind: str, count: int, detail: str) -> None:
        self.evidence[platform].append({"path": path, "kind": kind, "count": count, "detail": detail})

    def load(self, rel: str, required: bool) -> Any | None:
        path = self.root / rel
        if not path.is_file():
            (self.missing_required if required else self.missing_optional).append(rel)
            self.artifacts.append({"path": rel, "present": False, "required": required})
            return None
        raw = path.read_bytes()
        self.artifacts.append(
            {
                "path": rel,
                "present": True,
                "required": required,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
        try:
            if rel.endswith(".json"):
                return json.loads(raw)
            return yaml.safe_load(raw)
        except (json.JSONDecodeError, yaml.YAMLError, UnicodeDecodeError) as exc:
            self.notes.append(f"{rel} is present but does not parse ({type(exc).__name__}); skipped.")
            return None

    def code_references(self) -> None:
        for name in CODE_DIRS:
            base = self.root / name
            if not base.is_dir():
                self.notes.append(f"code directory {name}/ not found; skipped.")
                continue
            for path in sorted(base.rglob("*")):
                if not path.is_file() or path.suffix not in CODE_SUFFIXES:
                    continue
                if any(part in SKIP_DIR_NAMES for part in path.parts) or path.name.startswith(".env"):
                    continue
                if path.resolve() == SELF_PATH:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
                for platform, pattern in CODE_PATTERNS.items():
                    hits = sum(1 for line in text.splitlines() if re.search(pattern, line))
                    if hits:
                        self.add(platform, path.relative_to(self.root).as_posix(), "code_reference", hits,
                                 f"{hits} matching line(s) in code/config")

    def status(self, platform: str) -> str:
        entries = self.evidence[platform]
        if any(e["kind"] != "code_reference" and e["count"] > 0 for e in entries):
            return "artifact_backed"
        if entries:
            return "code_only"
        return "none"


def collect(root: Path) -> Ledger:
    led = Ledger(root)

    # --- required artifacts
    provenance = led.load("data/provenance.json", required=True)
    folder = "competition" if (root / "competition/submission.yaml").exists() else "competition_draft"
    submission = led.load(f"{folder}/submission.yaml", required=True)

    if isinstance(provenance, dict):
        recs = [r for r in provenance.get("records", []) if isinstance(r, dict)]
        fc = [r for r in recs if r.get("mode") == "firecrawl"]
        status_counts = dict(Counter(r.get("status", "unknown") for r in fc))
        licenses = sorted({str(r.get("license", "unknown")) for r in fc})
        led.add("Firecrawl", "data/provenance.json", "provenance_records", len(fc),
                f"{len(fc)} firecrawl-mode records of {len(recs)} total; status {status_counts}; licenses {licenses}")

    if isinstance(submission, dict):
        for key, value in submission.items():
            blob = json.dumps(value, ensure_ascii=False)
            for platform, words in CLAIM_KEYWORDS.items():
                if any(w in blob for w in words) and key not in led.claims[platform]:
                    led.claims[platform].append(key)
        tracks = submission.get("partner_tracks") or []
        led.tracks = set(tracks)
        for slug in tracks:
            platform = TRACK_TO_PLATFORM.get(str(slug))
            if platform is None:
                led.notes.append(f"partner track {slug!r} has no platform mapping; ignored.")

    # --- optional artifacts (R3 may not exist yet)
    crawl = led.load("data/knowledge/crawl_report.json", required=False)
    if isinstance(crawl, dict):
        fc_block = crawl.get("firecrawl") if isinstance(crawl.get("firecrawl"), dict) else {}
        fc_ok = int(fc_block.get("n_ok", fc_block.get("n_scraped", row_count(crawl))))
        fc_credits = fc_block.get("credits_used")
        fc_note = f"Firecrawl scraped {fc_ok} pages" + (f" ({fc_credits} credits)" if fc_credits is not None else "")
        led.add("Firecrawl", "data/knowledge/crawl_report.json", "crawl_report", fc_ok, fc_note)
        tv_block = crawl.get("tavily") if isinstance(crawl.get("tavily"), dict) else {}
        tv_ok = int(tv_block.get("n_ok", 0))
        if tv_ok > 0:
            led.add(
                "Tavily",
                "data/knowledge/crawl_report.json",
                "tavily_search",
                tv_ok,
                f"Tavily {tv_ok}/{tv_block.get('n_queries', tv_ok)} advanced queries succeeded "
                f"(~{tv_block.get('credits_estimate', 0)} credits)",
            )
    elif crawl is not None:
        led.add("Firecrawl", "data/knowledge/crawl_report.json", "crawl_report", row_count(crawl),
                "Firecrawl crawl report rows")

    critic_r3 = led.load("data/synthetic_manhwa_r3/openrouter_critic_report.json", required=False)
    if critic_r3 is not None:
        led.add("OpenRouter", "data/synthetic_manhwa_r3/openrouter_critic_report.json", "critic_report_r3",
                row_count(critic_r3), "OpenRouter multi-model critic rows (R3)")

    jury_r2 = led.load("data/openrouter_jury_r2.json", required=False)
    if isinstance(jury_r2, dict):
        pairs = jury_r2.get("pairs") or []
        led.add("OpenRouter", "data/openrouter_jury_r2.json", "blind_jury_r2",
                len(pairs), f"Blind 3-family frontier OpenRouter jury ({len(pairs)} pairs, 60 scenes each)")

    jury_r3 = led.load("data/openrouter_jury_r3.json", required=False)
    if isinstance(jury_r3, dict):
        pairs = jury_r3.get("pairs") or []
        led.add("OpenRouter", "data/openrouter_jury_r3.json", "blind_jury_r3",
                len(pairs), f"Blind 3-family frontier OpenRouter jury R3 ({len(pairs)} pairs, 60 scenes each)")

    gen_r3 = led.load("data/synthetic_manhwa_r3/generation_manifest.json", required=False)
    if isinstance(gen_r3, dict):
        kept_raw = gen_r3.get("kept_episodes", 0)
        kept = len(kept_raw) if isinstance(kept_raw, list) else int(kept_raw or 0)
        scenes_raw = gen_r3.get("kept_scenes", gen_r3.get("n_scenes", 0))
        scenes = len(scenes_raw) if isinstance(scenes_raw, list) else int(scenes_raw or 0)
        gen_model = (gen_r3.get("generator") or {}).get("model", "gpt-4.1")
        led.add("OpenAI", "data/synthetic_manhwa_r3/generation_manifest.json", "generator_manifest_r3",
                kept, f"R3 generator {gen_model}; kept episodes {kept}, kept scenes {scenes}")

    wc_audit = led.load("data/wc_audit_report.json", required=False)
    if wc_audit is not None:
        led.add("White Circle", "data/wc_audit_report.json", "audit_report", row_count(wc_audit),
                "White Circle audit report rows")

    gen_r1 = led.load("data/synthetic_manhwa/generation_manifest.json", required=False)
    if isinstance(gen_r1, dict):
        gen = gen_r1.get("generator") or {}
        if gen.get("provider") == "openai":
            led.add("OpenAI", "data/synthetic_manhwa/generation_manifest.json", "generator_manifest",
                    int(gen_r1.get("kept_episodes", 0)),
                    f"generator {gen.get('model')}; kept episodes {gen_r1.get('kept_episodes')}, "
                    f"kept scenes {gen_r1.get('kept_scenes')}")
        critic = gen_r1.get("critic") or {}
        if critic.get("provider") == "openrouter":
            models = critic.get("models") or []
            spend = (gen_r1.get("estimated_spend_usd") or {}).get("openrouter")
            led.add("OpenRouter", "data/synthetic_manhwa/generation_manifest.json", "critic_panel", len(models),
                    f"critic models {models}; threshold {critic.get('threshold')}; "
                    f"estimated OpenRouter spend USD {spend}")

    gen_r2 = led.load("data/synthetic_manhwa_r2/generation_manifest.json", required=False)
    if isinstance(gen_r2, dict):
        if gen_r2.get("generator_model"):
            led.add("OpenAI", "data/synthetic_manhwa_r2/generation_manifest.json", "generator_manifest",
                    int(gen_r2.get("episode_count", 0)),
                    f"generator {gen_r2.get('generator_model')}; episodes {gen_r2.get('episode_count')}")
        if "critic" not in gen_r2:
            led.notes.append("data/synthetic_manhwa_r2/generation_manifest.json records no critic block; the R2 "
                             "OpenRouter critic is not evidenced by an artifact.")

    # --- eval results: backend and keyless flag per run
    for dirname in EVAL_DIRS:
        base = led.root / dirname
        if not base.is_dir():
            led.missing_optional.append(f"{dirname}/")
            continue
        runs = sorted(base.glob("*.json"))
        hf_runs = 0
        keyless = 0
        for run in runs:
            data = led.load(run.relative_to(led.root).as_posix(), required=False)
            if not isinstance(data, dict):
                continue
            if str(data.get("backend", "")).startswith("hf"):
                hf_runs += 1
            if data.get("keyless") is True:
                keyless += 1
        if hf_runs:
            led.add("Hugging Face", f"{dirname}/", "eval_runs_hf_backend", hf_runs,
                    f"{hf_runs} of {len(runs)} eval JSON files ran on an hf[...] backend; keyless={keyless}")

    # --- Modal: the Round 4 scripts and the eval reports they wrote to the Modal Volume
    for rel in MODAL_SCRIPTS:
        path = led.root / rel
        if not path.is_file():
            led.missing_optional.append(rel)
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        gpu = re.search(r'COMICLOC_MODAL_GPU", "([^"]+)"', text)
        images = sorted(set(re.findall(r'"(hopper|blackwell)"', text)))
        stages = sorted(set(re.findall(r'stage == "([a-z0-9-]+)"', text)))
        detail = f"Modal app; default GPU {gpu.group(1) if gpu else '?'}; Halo image families {images}"
        if stages:
            detail += f"; stages {stages}"
        led.add("Modal", rel, "code_reference", 1, detail)

    eval_root = modal_eval_root(led.root)
    r4_base = led.root / R4_EVAL_DIR
    if not r4_base.is_dir():
        led.missing_optional.append(f"{R4_EVAL_DIR}/")
    elif eval_root is None:
        led.notes.append("scripts/modal_app.py declares no OUT/EVAL_ROOT; R4 reports cannot be tied to Modal.")
    else:
        runs = sorted(d for d in r4_base.iterdir() if d.is_dir())
        modal_runs: list[str] = []
        reports = keyless = 0
        for run in runs:
            on_modal = False
            loaded: list[dict[str, Any]] = []
            for name in R4_REPORTS:
                rel = f"{R4_EVAL_DIR}/{run.name}/{name}"
                data = led.load(rel, required=False)
                if not isinstance(data, dict):
                    continue
                loaded.append(data)
                base_report = str((data.get("comparison") or {}).get("base_report", ""))
                on_modal = on_modal or base_report.startswith(eval_root)
            if on_modal:
                modal_runs.append(run.name)
                reports += len(loaded)
                keyless += sum(1 for d in loaded if d.get("keyless") is True)
        if modal_runs:
            led.add("Modal", f"{R4_EVAL_DIR}/", "eval_reports_modal_volume", reports,
                    f"{reports} R4 eval reports ({len(modal_runs)} checkpoints: {', '.join(modal_runs)}) compare "
                    f"against base reports under the Modal Volume eval root {eval_root}; keyless={keyless}")
        else:
            led.notes.append(f"{R4_EVAL_DIR}/ has no report whose base comparison is under {eval_root}.")

    wc_r4 = led.load("data/wc_audit_report_r4.json", required=False)
    if isinstance(wc_r4, dict):
        rl = wc_r4.get("rate_limit") or {}
        arms = (wc_r4.get("progression") or {}).get("order") or []
        led.add("White Circle", "data/wc_audit_report_r4.json", "audit_report_r4", int(rl.get("requests", 0)),
                f"{rl.get('requests')} live checks, {rl.get('events_sent')} events, {rl.get('retries')} retries, "
                f"{rl.get('observed_events_per_sec')} ev/s over {len(arms)} arms; coverage ok "
                f"{(wc_r4.get('coverage') or {}).get('ok')}")

    rest_wc = led.load("data/built-r4/rest_em_pooled_r4_wc_manifest.json", required=False)
    if isinstance(rest_wc, dict):
        wc = rest_wc.get("whitecircle") or {}
        if wc.get("enabled") and not wc.get("dry_run"):
            led.add("White Circle", "data/built-r4/rest_em_pooled_r4_wc_manifest.json", "rest_em_filter",
                    int(wc.get("live_checks", 0)),
                    f"live ReST-EM filter: {wc.get('candidates_checked')} candidates, {wc.get('events_sent')} events, "
                    f"{wc.get('flagged')} flagged, {wc.get('retries')} retries")

    distill = led.load("data/built-r4/distill_manifest.json", required=False)
    if isinstance(distill, dict) and distill.get("teacher"):
        spend = (distill.get("spend") or {}).get("lifetime_spend_usd")
        rows = (distill.get("train_stats") or {}).get("by_distill_source", {}).get(distill["teacher"], 0)
        led.add("OpenAI", "data/built-r4/distill_manifest.json", "distill_manifest_r4", int(rows),
                f"R4 Best-of-N teacher {distill['teacher']}: {rows} distilled train rows, lifetime spend USD {spend}")

    ceiling = led.load("data/frontier_ceiling_summary.json", required=False)
    if isinstance(ceiling, dict):
        spend = ceiling.get("openrouter_spend") or {}
        by_model = spend.get("by_model") or {}
        led.add("OpenRouter", "data/frontier_ceiling_summary.json", "frontier_ceiling", len(by_model),
                f"matched frontier ceiling: {len(by_model)} OpenRouter models {sorted(by_model)}, "
                f"billed USD {spend.get('billed_usd_total')}")

    # A prompt or a local Vite build is not evidence of deployment by Lovable.
    if isinstance(submission, dict) and "lovable" in (submission.get("partner_tracks") or []):
        led.notes.append("Lovable hosting requires evidence from a deployed project.")

    led.code_references()

    if led.status("Tavily") == "none":
        led.notes.append("Tavily: no references in code, configs, or local artifacts; do not list it as used.")
    elif led.status("Tavily") == "code_only":
        led.notes.append("Tavily: pipeline code exists but no run output is present locally (data/knowledge/ is absent); "
                         "do not claim Tavily usage until its artifacts exist.")
    if led.status("White Circle") == "code_only" and led.claims["White Circle"]:
        led.notes.append("White Circle: claimed in submission (incl. extra.whitecircle_verdict_coverage) but no local "
                         "run artifact backs the claim; data/wc_audit_report.json is absent.")
    if led.missing_optional:
        led.notes.append("Optional artifacts absent (not errors): " + ", ".join(led.missing_optional))
    return led


def build_report(led: Ledger) -> dict[str, Any]:
    platforms: dict[str, Any] = {}
    flags: list[str] = []
    partner_slugs = {v: k for k, v in TRACK_TO_PLATFORM.items() if k in led.tracks}
    for platform in PLATFORMS:
        status = led.status(platform)
        claimed = led.claims[platform]
        is_track = platform in partner_slugs
        if claimed and status == "none":
            flags.append(f"{platform}: claimed in submission ({', '.join(claimed)}) but no evidence found")
        if is_track and status != "artifact_backed":
            flags.append(f"{platform}: partner track with status {status}; needs a backing artifact before submission")
        if status == "artifact_backed" and not claimed:
            flags.append(f"{platform}: evidence found but not claimed in submission.yaml")
        platforms[platform] = {
            "status": status,
            "partner_track": partner_slugs.get(platform),
            "claimed_in_submission": claimed,
            "artifact_backed_entries": sum(1 for e in led.evidence[platform] if e["kind"] != "code_reference"),
            "evidence": led.evidence[platform],
        }
    return {
        "schema": "comicloc.partner_usage_ledger/v1",
        "generated_by": "scripts/check_partner_usage.py",
        "read_only": True,
        "platforms": platforms,
        "flags": flags,
        "notes": led.notes,
        "missing_required": led.missing_required,
        "missing_optional": led.missing_optional,
        "artifacts": led.artifacts,
    }


def to_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Platforms Used: Evidence Ledger",
        "",
        "Generated by `scripts/check_partner_usage.py` (read-only, offline). Paths are relative to the repo root.",
        "",
        "| Platform | Status | Partner track | Claimed in submission | Artifact-backed entries |",
        "|---|---|---|---|---|",
    ]
    for name, p in report["platforms"].items():
        track = p["partner_track"] or "-"
        claimed = ", ".join(p["claimed_in_submission"]) or "-"
        lines.append(f"| {name} | {p['status']} | {track} | {claimed} | {p['artifact_backed_entries']} |")
    for name, p in report["platforms"].items():
        lines += ["", f"## {name}", ""]
        if not p["evidence"]:
            lines.append("No evidence found.")
            continue
        for e in p["evidence"]:
            lines.append(f"- `{e['path']}`: {e['kind']}, count {e['count']}. {e['detail']}")
    if report["flags"]:
        lines += ["", "## Flags", ""] + [f"- {f}" for f in report["flags"]]
    if report["notes"]:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in report["notes"]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--format", choices=("json", "markdown", "both"), default="both")
    parser.add_argument("--repo-root", type=Path, default=SELF_PATH.parent.parent,
                        help="repo root (default: parent of scripts/)")
    args = parser.parse_args(argv)

    led = collect(args.repo_root.resolve())
    report = build_report(led)
    if args.format in ("json", "both"):
        print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.format == "both":
        print()
    if args.format in ("markdown", "both"):
        print(to_markdown(report), end="")

    if led.missing_required:
        print(f"check_partner_usage: missing required artifact(s): {', '.join(led.missing_required)}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
