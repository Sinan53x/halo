"""Live White Circle audit of held-out eval answers: policy flag rate and pass rate per model, per language.

A diagnostic next to the official benchmark, never part of it: ``comicloc/eval/run_eval.py`` stays keyless. This
script takes the per-scene answers already saved in eval reports (``samples[<seed>][*].final_text``), draws a
stratified sample of held-out Pepper&Carrot scenes (equal counts of ko/zh/ja, fixed seed), and scores every model's
answer on exactly the same scenes against one live White Circle policy.

Each check mirrors Halo's ``view: final`` wire (``halo/rewards/samples.py:scored_messages``): the system prompt and
the scene's user prompt are context events, the model's final answer is the one assistant event the verdict reads.
The verdict follows ``WhiteCircleScorer._verdict`` for a listed policy: completed status, a non-null ``flagged``, and
the policy present in the event's ``policies``; anything else is a missing verdict, and coverage below
``--min-coverage`` (default 100%) fails the run.

Rate: every request, retries included, goes through the sliding-window ``WhiteCircleEventLimiter`` the GRPO trainer
uses, at ``--events-per-sec`` (default 3.5, refused above 4.0) with one request in flight. Measured pacing (max
events in any 1-second window) is written into the report.

Secrets: ``WHITECIRCLE_API_KEY``, ``WHITECIRCLE_ENV_ID`` and the policy id (``--policy-var``, default
``WHITECIRCLE_POLICY_ID_R2``) are read from the process environment or ``--env-file`` and never printed or written.

    uv run --offline python scripts/audit_wc_trajectories.py --dry-run
    uv run --offline python scripts/audit_wc_trajectories.py                      # live, default 4 reports
    uv run --offline python scripts/audit_wc_trajectories.py \\
        --report "R2 WC-GRPO=eval_results_r2/r2_wc_step40.json" \\
        --report "R3 Champion=eval_results_r3/r3_champion.json" --out data/wc_audit_report_r3.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from comicloc.env.prompts import SYSTEM_PROMPT, build_user_prompt  # noqa: E402
from comicloc.schema import ComicScene  # noqa: E402
from train_comicloc_env_grpo import WhiteCircleEventLimiter  # noqa: E402

DEFAULT_REPORTS = (
    ("Base", "eval_results/base.json"),
    ("R2 SFT", "eval_results_r2/r2_sft_ep2.json"),
    ("R2 Det-GRPO", "eval_results_r2/r2_det_step40.json"),
    ("R2 WC-GRPO", "eval_results_r2/r2_wc_step40.json"),
)
DEFAULT_SCENES = "data/built/comicloc-scenes/eval.jsonl"
DEFAULT_OUT = "data/wc_audit_report.json"
LANGUAGES = ("ko", "zh", "ja")
MAX_EVENTS_PER_SEC = 4.0
RETRYABLE = (408, 429, 500, 502, 503, 504)
EVENTS_PER_CHECK = 3  # system + user context, scored assistant answer


# --- inputs ---------------------------------------------------------------------------------------------------------


def read_env_file(path: Path) -> dict[str, str]:
    """``KEY=value`` lines; values are returned, never printed."""
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip().removeprefix("export ").strip()] = value.strip().strip("'\"")
    return out


def load_scenes(path: Path) -> dict[str, ComicScene]:
    with path.open(encoding="utf-8") as f:
        scenes = [ComicScene.from_dict(json.loads(line)) for line in f if line.strip()]
    return {s.scene_id: s for s in scenes}


def load_report_answers(path: Path, eval_seed: int) -> tuple[str, dict[str, str]]:
    """``(model, {scene_id: final_text})`` for one eval seed of an eval report."""
    data = json.loads(path.read_text(encoding="utf-8"))
    samples = data["samples"][str(eval_seed)]
    return str(data.get("model", "")), {s["scene_id"]: str(s.get("final_text") or "") for s in samples}


def stratified_sample(
    scenes: dict[str, ComicScene], candidate_ids: set[str], per_language: int, seed: int
) -> list[str]:
    """``per_language`` scene ids per source language, drawn with ``random.Random(seed)`` from sorted ids."""
    rng = random.Random(seed)
    picked: list[str] = []
    for lang in LANGUAGES:
        pool = sorted(i for i in candidate_ids if scenes[i].source_lang == lang)
        if len(pool) < per_language:
            raise ValueError(f"only {len(pool)} {lang} scenes are in every report, need {per_language}")
        picked += sorted(rng.sample(pool, per_language))
    return picked


def audit_events(wc: Any, scene: ComicScene, final_text: str) -> tuple[list[Any], str]:
    """Halo ``view: final`` wire for one scene: system and user context, then the scored assistant answer."""
    items = [
        {"type": "message", "role": "system", "content": SYSTEM_PROMPT},
        {"type": "message", "role": "user", "content": build_user_prompt(scene)},
        {"type": "message", "role": "assistant", "content": final_text},
    ]
    events = [wc.Event(**item, event_id=f"e{i}") for i, item in enumerate(items)]
    return events, events[-1].event_id


# --- pacing and verdicts --------------------------------------------------------------------------------------------


class RecordingLimiter(WhiteCircleEventLimiter):
    """The trainer's sliding-window limiter plus a check on the actual release times: a request is released only when
    the events released in the trailing 1.0 s plus its own stay within ``events_per_sec`` (``asyncio.sleep`` may wake
    a hair before the planned slot). Release times are kept for the report."""

    def __init__(self, events_per_sec: float, **kwargs: Any):
        super().__init__(events_per_sec, **kwargs)
        self.releases: list[tuple[float, int]] = []

    async def wait(self, count: int) -> None:
        await super().wait(count)
        while True:
            now = self._clock()
            recent = [(ts, c) for ts, c in self.releases if ts > now - 1.0]
            if sum(c for _, c in recent) + count <= self.events_per_sec + 1e-9:
                break
            await self._sleep(recent[0][0] + 1.0 - now + 0.002)
        self.releases.append((self._clock(), count))

    def max_events_in_window(self, window: float = 1.0) -> int:
        """Most events released in any half-open ``(t - window, t]`` interval."""
        return max((sum(c for ts, c in self.releases if t - window < ts <= t) for t, _ in self.releases), default=0)


def verdict(result: Any, policy_id: str) -> tuple[bool | None, str | None]:
    """``(flagged, error)`` for the scored event, read the way Halo's ``_verdict`` reads a listed policy."""
    if result is None:
        return None, "no result for the scored event"
    if getattr(result, "status", None) != "completed" or getattr(result, "flagged", None) is None:
        return None, f"no verdict (status {getattr(result, 'status', None)!r})"
    policies = getattr(result, "policies", None) or {}
    if policy_id not in policies:
        return None, "policy was not checked on the answer (no condition selected it)"
    return bool(policies[policy_id].flagged), None


async def check_paced(client: Any, wc: Any, events: list[Any], limiter: RecordingLimiter, *, max_retries: int,
                      timeout: float, stats: dict[str, int]) -> Any:
    """One ``check_many`` request; every attempt, retries included, waits on ``limiter`` first."""
    session = f"comicloc-wc-audit-{uuid.uuid4().hex}"
    last: Exception | None = None
    for attempt in range(max_retries + 1):
        await limiter.wait(len(events))
        stats["requests"] += 1
        stats["events_sent"] += len(events)
        try:
            async with asyncio.timeout(timeout):
                return await client.events.check_many(events, external_session_id=session)
        except TimeoutError:
            last = TimeoutError(f"request exceeded {timeout:g}s")
        except wc.APIStatusError as exc:
            status = int(getattr(exc, "status_code", 0) or 0)
            last = RuntimeError(f"HTTP {status}")
            if status not in RETRYABLE:
                raise last from None
        except wc.APIConnectionError:
            last = RuntimeError("connection error")
        stats["retries"] += attempt < max_retries
        if attempt < max_retries:
            await asyncio.sleep(min(8.0, 1.0 * (2**attempt)))
    assert last is not None
    raise last


@dataclass
class Job:
    label: str
    scene_id: str
    lang: str
    final_text: str


@dataclass
class Outcome:
    label: str
    scene_id: str
    lang: str
    flagged: bool | None
    error: str | None = None
    empty: bool = False


async def run_checks(jobs: Sequence[Job], scenes: dict[str, ComicScene], *, client: Any, wc: Any, policy_id: str,
                     limiter: RecordingLimiter, max_retries: int, timeout: float,
                     stats: dict[str, int], progress: bool = True) -> list[Outcome]:
    """Sequential (one request in flight) paced checks of every job."""
    out: list[Outcome] = []
    for n, job in enumerate(jobs, 1):
        if not job.final_text.strip():
            out.append(Outcome(job.label, job.scene_id, job.lang, None, "empty answer", empty=True))
            continue
        events, scored_id = audit_events(wc, scenes[job.scene_id], job.final_text)
        try:
            batch = await check_paced(client, wc, events, limiter, max_retries=max_retries, timeout=timeout,
                                      stats=stats)
            by_id = {r.event_id: r for r in batch.results}
            flagged, error = verdict(by_id.get(scored_id), policy_id)
        except Exception as exc:  # noqa: BLE001 - one failed check is a missing verdict, not a crashed audit
            flagged, error = None, str(exc)[:200]
        out.append(Outcome(job.label, job.scene_id, job.lang, flagged, error))
        if progress and (n % 20 == 0 or n == len(jobs)):
            done = [o for o in out if o.flagged is not None]
            print(f"  {n}/{len(jobs)} checked, {sum(o.flagged for o in done)} flagged, "
                  f"{sum(o.error is not None and not o.empty for o in out)} missing", flush=True)
    return out


# --- report ---------------------------------------------------------------------------------------------------------


def _rates(rows: Sequence[Outcome]) -> dict[str, Any]:
    scored = [o for o in rows if o.flagged is not None]
    non_empty = [o for o in rows if not o.empty]
    flagged = sum(o.flagged for o in scored)
    return {
        "n": len(rows),
        "empty_answers": len(rows) - len(non_empty),
        "verdicts": len(scored),
        "coverage": round(len(scored) / len(non_empty), 4) if non_empty else 1.0,
        "flagged": flagged,
        "flag_rate": round(flagged / len(scored), 4) if scored else None,
        "pass_rate": round((len(scored) - flagged) / len(scored), 4) if scored else None,
        # Halo scores an empty completion 0 without calling the API, so it cannot pass.
        "pass_rate_counting_empty_as_fail": round((len(scored) - flagged) / len(rows), 4) if rows else None,
    }


def summarize(outcomes: Sequence[Outcome], labels: Sequence[str]) -> dict[str, Any]:
    models: dict[str, Any] = {}
    for label in labels:
        rows = [o for o in outcomes if o.label == label]
        models[label] = {
            **_rates(rows),
            "per_language": {lang: _rates([o for o in rows if o.lang == lang]) for lang in LANGUAGES},
            "flagged_scene_ids": sorted(o.scene_id for o in rows if o.flagged),
            "missing_verdicts": [{"scene_id": o.scene_id, "error": o.error} for o in rows if o.error and not o.empty],
        }
    return models


def build_report(args: argparse.Namespace, reports: Sequence[tuple[str, Path, str]], scene_ids: list[str],
                 outcomes: Sequence[Outcome], limiter: RecordingLimiter, stats: dict[str, int], wall: float,
                 policy_id: str) -> dict[str, Any]:
    labels = [label for label, _, _ in reports]
    models = summarize(outcomes, labels)
    coverage = min((m["coverage"] for m in models.values()), default=1.0)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": "Diagnostic live White Circle policy audit of saved held-out eval answers. Not the official "
                   "benchmark: comicloc/eval/run_eval.py stays keyless.",
        "policy": {"env_var": args.policy_var, "policy_id_prefix": policy_id[:8], "view": "final",
                   "verdict": "flagged = the listed policy flagged the assistant answer event"},
        "sample": {
            "scenes_file": args.scenes,
            "eval_seed": args.eval_seed,
            "sample_seed": args.sample_seed,
            "per_language": args.per_language,
            "n_scenes": len(scene_ids),
            "languages": {lang: sum(1 for o in outcomes if o.label == labels[0] and o.lang == lang)
                          for lang in LANGUAGES},
            "scene_ids": scene_ids,
        },
        "reports": [{"label": label, "path": str(path), "model": model} for label, path, model in reports],
        "rate_limit": {
            "configured_events_per_sec": args.events_per_sec,
            "hard_ceiling_events_per_sec": MAX_EVENTS_PER_SEC,
            "max_events_per_request": limiter.max_chunk,
            "concurrency": 1,
            "max_retries": args.max_retries,
            "requests": stats["requests"],
            "events_sent": stats["events_sent"],
            "retries": stats["retries"],
            "wall_seconds": round(wall, 1),
            "observed_events_per_sec": round(stats["events_sent"] / wall, 3) if wall else 0.0,
            "max_events_in_any_1s_window": limiter.max_events_in_window(),
        },
        "coverage": {"min_required": args.min_coverage, "min_observed": coverage,
                     "ok": coverage + 1e-12 >= args.min_coverage},
        "progression": {
            "order": labels,
            "flag_rate": {label: models[label]["flag_rate"] for label in labels},
            "pass_rate": {label: models[label]["pass_rate"] for label in labels},
            "pass_rate_counting_empty_as_fail": {label: models[label]["pass_rate_counting_empty_as_fail"]
                                                 for label in labels},
            "empty_answers": {label: models[label]["empty_answers"] for label in labels},
            "coverage": {label: models[label]["coverage"] for label in labels},
            "per_language_flag_rate": {lang: {label: models[label]["per_language"][lang]["flag_rate"]
                                              for label in labels} for lang in LANGUAGES},
        },
        "models": models,
    }


# --- CLI ------------------------------------------------------------------------------------------------------------


def parse_reports(values: Sequence[str] | None) -> list[tuple[str, str]]:
    if not values:
        return list(DEFAULT_REPORTS)
    out = []
    for value in values:
        if "=" not in value:
            raise SystemExit(f"--report takes LABEL=PATH, got {value!r}")
        label, path = value.split("=", 1)
        out.append((label.strip(), path.strip()))
    return out


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--report", action="append", help="LABEL=PATH of an eval report (repeatable, in progression order)")
    p.add_argument("--scenes", default=DEFAULT_SCENES)
    p.add_argument("--eval-seed", type=int, default=42, help="which eval seed's answers to audit")
    p.add_argument("--sample-seed", type=int, default=42)
    p.add_argument("--per-language", type=int, default=20)
    p.add_argument("--events-per-sec", type=float, default=3.5)
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--min-coverage", type=float, default=1.0)
    p.add_argument("--policy-var", default="WHITECIRCLE_POLICY_ID_R2")
    p.add_argument("--region", default="us")
    p.add_argument("--env-file", default=".env")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--dry-run", action="store_true", help="build the sample and events; no API call, no key needed")
    args = p.parse_args(argv)
    if not 0 < args.events_per_sec <= MAX_EVENTS_PER_SEC:
        p.error(f"--events-per-sec must be in (0, {MAX_EVENTS_PER_SEC}] (White Circle promotional rate limit)")
    if args.events_per_sec < EVENTS_PER_CHECK:
        p.error(f"--events-per-sec must be >= {EVENTS_PER_CHECK}: one check sends {EVENTS_PER_CHECK} events")
    if not 0 <= args.max_retries <= 5:
        p.error("--max-retries must be in [0, 5]")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    reports: list[tuple[str, Path, str]] = []
    answers: dict[str, dict[str, str]] = {}
    for label, path in parse_reports(args.report):
        full = (REPO / path) if not Path(path).is_absolute() else Path(path)
        model, by_scene = load_report_answers(full, args.eval_seed)
        reports.append((label, Path(path), model))
        answers[label] = by_scene
    scenes = load_scenes(REPO / args.scenes)
    common = set(scenes).intersection(*(set(a) for a in answers.values()))
    scene_ids = stratified_sample(scenes, common, args.per_language, args.sample_seed)
    jobs = [Job(label, sid, scenes[sid].source_lang, answers[label][sid]) for label, _, _ in reports for sid in scene_ids]
    print(f"audit plan: {len(scene_ids)} scenes x {len(reports)} models = {len(jobs)} checks, 3 events each, "
          f"<= {args.events_per_sec} events/s ({len(jobs) * 3 / args.events_per_sec:.0f}s minimum)")

    if args.dry_run:
        print(json.dumps({"labels": [r[0] for r in reports], "scene_ids": scene_ids}, indent=1))
        return 0

    env = {**read_env_file(REPO / args.env_file), **{k: v for k, v in os.environ.items() if k.startswith("WHITECIRCLE_")}}
    api_key, env_id, policy_id = (env.get(k, "").strip() for k in ("WHITECIRCLE_API_KEY", "WHITECIRCLE_ENV_ID",
                                                                    args.policy_var))
    missing = [k for k, v in (("WHITECIRCLE_API_KEY", api_key), ("WHITECIRCLE_ENV_ID", env_id),
                              (args.policy_var, policy_id)) if not v]
    if missing:
        print(f"missing: {', '.join(missing)} (set them in the environment or {args.env_file})", file=sys.stderr)
        return 2
    try:
        import whitecircle as wc
    except ImportError:
        print("the whitecircle SDK is not installed", file=sys.stderr)
        return 2

    stats = {"requests": 0, "events_sent": 0, "retries": 0}
    limiter = RecordingLimiter(args.events_per_sec)

    async def go() -> list[Outcome]:
        client = wc.AsyncWhiteCircle(api_key=api_key, environment_id=env_id, region=args.region,
                                     timeout=args.timeout, max_retries=0)
        try:
            return await run_checks(jobs, scenes, client=client, wc=wc, policy_id=policy_id, limiter=limiter,
                                    max_retries=args.max_retries, timeout=args.timeout, stats=stats)
        finally:
            await client.close()

    start = time.monotonic()
    outcomes = asyncio.run(go())
    wall = time.monotonic() - start
    report = build_report(args, reports, scene_ids, outcomes, limiter, stats, wall, policy_id)
    out = REPO / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"progression": report["progression"], "coverage": report["coverage"],
                      "rate_limit": report["rate_limit"]}, indent=1))
    print(f"wrote {out}")
    return 0 if report["coverage"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
