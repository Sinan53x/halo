"""Halo environmental GRPO entry point with the `comicloc` environment registered.

Halo resolves `environment_type` against factories registered in the training process (custom.md, "Register it"),
so this wrapper registers `comicloc` (comicloc.env.halo_env) and then runs Halo's own stock script unchanged:

    CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/train_comicloc_env_grpo.py <config.yaml> [--key=value]

HALO_ROOT (default /workspace, the Halo 1.3.0 checkout inside the image) locates scripts/training/grpo/environmental.py.
The ComicLoc repo root must be importable on every Ray node (PYTHONPATH): actors unpickle the factory by module, and
the White Circle guard installs there through Ray's worker_process_setup_hook rather than relying on trainer-process
monkeypatch inheritance.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import math
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_NAME = "comicloc"
WC_MAX_EVENTS_PER_SEC_ENV = "COMICLOC_WC_MAX_EVENTS_PER_SEC"
WC_MIN_VERDICT_COVERAGE_ENV = "COMICLOC_WC_MIN_VERDICT_COVERAGE"
WC_RATE_STATE_ENV = "COMICLOC_WC_RATE_STATE"
WC_COVERAGE_STATE_ENV = "COMICLOC_WC_COVERAGE_STATE"
WC_MAX_EVENTS_PER_CALL = 5
WC_PROMO_HARD_CEILING = 4.9
WC_MIN_ALLOWED_COVERAGE = 0.50
RAY_WORKER_SETUP_HOOK = "scripts.train_comicloc_env_grpo.install_whitecircle_worker_guard"
logger = logging.getLogger(__name__)


def _env_float(env: dict[str, str], name: str, default: float, *, lower: float, upper: float) -> float:
    try:
        value = float(env.get(name, default))
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {env.get(name)!r}") from exc
    if not lower <= value <= upper:
        raise ValueError(f"{name} must be in [{lower}, {upper}], got {value}")
    return value


def whitecircle_guard_settings(env: dict[str, str] | None = None) -> tuple[float, float]:
    """``(events/sec, minimum verdict coverage)`` for the ComicLoc White Circle guard.

    Strictly stays below the 5 policy checks/sec promo cap (max 4.9) and refuses disabling coverage (<0.50).
    """
    env = os.environ if env is None else env
    return (
        _env_float(env, WC_MAX_EVENTS_PER_SEC_ENV, 4.5, lower=0.1, upper=WC_PROMO_HARD_CEILING),
        _env_float(env, WC_MIN_VERDICT_COVERAGE_ENV, 0.90, lower=WC_MIN_ALLOWED_COVERAGE, upper=1.0),
    )


class WhiteCircleEventLimiter:
    """True 1.0-second sliding-window event limiter shared across Ray actor processes.

    Guarantees that the total events dispatched in ANY 1.0-second window never exceed ``events_per_sec``
    (neither across chunks nor across retries or sibling actor processes on the node).
    """

    def __init__(
        self,
        events_per_sec: float,
        *,
        clock=time.monotonic,
        sleep=asyncio.sleep,
        state_path: Path | None = None,
        shared_clock=time.time,
    ):
        if events_per_sec <= 0:
            raise ValueError("events_per_sec must be positive")
        self.events_per_sec = float(events_per_sec)
        self.max_chunk = min(WC_MAX_EVENTS_PER_CALL, max(1, int(math.floor(self.events_per_sec + 1e-9))))
        self._clock = clock
        self._sleep = sleep
        self._entries: list[tuple[float, int]] = []
        self._lock = asyncio.Lock()
        self._state_path = state_path
        self._shared_clock = shared_clock

    def _plan_slot(self, entries: list[tuple[float, int]], now: float, count: int) -> tuple[float, list[tuple[float, int]]]:
        """Compute earliest start time >= now where sliding 1.0s sum + count <= events_per_sec."""
        window = [(float(ts), int(c)) for ts, c in entries if float(ts) > now - 1.0]
        window.sort(key=lambda item: item[0])
        start = now
        while True:
            active = [(ts, c) for ts, c in window if ts > start - 1.0 + 1e-12]
            used = sum(c for _, c in active)
            if used + count <= self.events_per_sec + 1e-9:
                active.append((start, count))
                return start, active
            # Advance start to when the earliest active entry ages out of the 1.0s window.
            start = max(start, active[0][0] + 1.0)
            window = active

    async def wait(self, count: int) -> None:
        if not 1 <= count <= self.max_chunk:
            raise ValueError(f"a White Circle rate-limited call carries 1..{self.max_chunk} events at {self.events_per_sec}/s, got {count}")
        if self._state_path is None:
            async with self._lock:
                now = self._clock()
                start, self._entries = self._plan_slot(self._entries, now, count)
                delay = max(0.0, start - now)
        else:
            delay = await asyncio.to_thread(self._reserve_shared, count)
        if delay:
            await self._sleep(delay)

    def _reserve_shared(self, count: int) -> float:
        """Reserve ``count`` in the node-local sliding-window state file and return wait seconds."""
        import fcntl

        path = self._state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            handle.seek(0)
            raw = handle.read().strip()
            entries: list[tuple[float, int]] = []
            if raw:
                try:
                    data = json.loads(raw)
                    if isinstance(data, list):
                        entries = [(float(x[0]), int(x[1])) for x in data if isinstance(x, list) and len(x) == 2]
                except (ValueError, TypeError):
                    entries = []
            now = self._shared_clock()
            start, updated = self._plan_slot(entries, now, count)
            handle.seek(0)
            handle.truncate()
            handle.write(json.dumps([[round(ts, 9), c] for ts, c in updated]))
            handle.flush()
            os.fsync(handle.fileno())
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            return max(0.0, start - now)


def whitecircle_rate_state_path(env: dict[str, str] | None = None) -> Path:
    """The node-local shared limiter state; one per user because the promotional cap is account/project scoped."""
    env = os.environ if env is None else env
    return Path(env.get(WC_RATE_STATE_ENV) or Path(tempfile.gettempdir()) / f"comicloc-wc-rate-{os.getuid()}.json")


def whitecircle_coverage_state_path(env: dict[str, str] | None = None) -> Path:
    """Node-local shared verdict-coverage log checked by the trainer before optimizer updates."""
    env = os.environ if env is None else env
    return Path(env.get(WC_COVERAGE_STATE_ENV) or Path(tempfile.gettempdir()) / f"comicloc-wc-coverage-{os.getuid()}.json")


def reset_coverage_state(state_path: Path | None = None) -> None:
    path = whitecircle_coverage_state_path() if state_path is None else state_path
    if path.exists():
        path.unlink()


def record_verdict_coverage(results: list[Any], minimum: float, *, state_path: Path | None = None) -> float:
    """Atomically record scored/total verdict counts and any breach for trainer-process enforcement."""
    import fcntl

    coverage = verdict_coverage(results)
    scored = sum(1 for r in results if getattr(r, "score", None) is not None)
    total = len(results)
    breached = coverage + 1e-12 < minimum
    path = whitecircle_coverage_state_path() if state_path is None else state_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.seek(0)
        raw = handle.read().strip()
        try:
            state = json.loads(raw) if raw else {}
            if not isinstance(state, dict):
                state = {}
        except ValueError:
            state = {}
        state["scored"] = int(state.get("scored", 0)) + scored
        state["total"] = int(state.get("total", 0)) + total
        state["last_batch_coverage"] = coverage
        if breached:
            state["breached"] = True
            state["breach_reason"] = (
                f"White Circle verdict coverage {coverage:.3f} ({scored}/{total}) dropped below minimum {minimum:.3f}"
            )
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps(state))
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return coverage


def require_trainer_coverage_ok(minimum: float, *, state_path: Path | None = None) -> float:
    """Run in the trainer process before updating weights: hard-aborts even if Ray actors masked an actor exception."""
    path = whitecircle_coverage_state_path() if state_path is None else state_path
    if not path.exists():
        return 1.0
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 1.0
    if not isinstance(state, dict):
        return 1.0
    if state.get("breached"):
        raise RuntimeError(str(state.get("breach_reason") or "White Circle verdict coverage breached"))
    total = int(state.get("total", 0))
    scored = int(state.get("scored", 0))
    if total > 0:
        cumulative = scored / total
        if cumulative + 1e-12 < minimum:
            raise RuntimeError(
                f"Cumulative White Circle verdict coverage {cumulative:.3f} ({scored}/{total}) is below {minimum:.3f}; "
                "aborting trainer step before updating weights."
            )
        return cumulative
    return 1.0


def whitecircle_rate_chunks(events: list[Any], max_batch: int = WC_MAX_EVENTS_PER_CALL):
    """Contiguous chunks of at most ``max_batch`` events, preserving conversation order."""
    if not 1 <= max_batch <= WC_MAX_EVENTS_PER_CALL:
        raise ValueError(f"max_batch must be in 1..{WC_MAX_EVENTS_PER_CALL}")
    for start in range(0, len(events), max_batch):
        yield events[start : start + max_batch]


def verdict_coverage(results: list[Any]) -> float:
    if not results:
        return 1.0
    scored = sum(1 for result in results if getattr(result, "score", None) is not None)
    return scored / len(results)


def require_verdict_coverage(results: list[Any], minimum: float) -> float:
    coverage = verdict_coverage(results)
    if coverage < 1.0:
        logger.warning("White Circle verdict coverage %.2f%% (%s/%s results scored)", coverage * 100,
                       sum(1 for r in results if getattr(r, "score", None) is not None), len(results))
    if coverage + 1e-12 < minimum:
        raise RuntimeError(
            f"White Circle verdict coverage {coverage:.3f} is below {minimum:.3f}; on_error=neutral would silently "
            "train on missing policy verdicts. Aborting instead."
        )
    return coverage


def config_uses_whitecircle(config_path: Path) -> bool:
    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return False
    return any(isinstance(term, dict) and term.get("source") == "whitecircle" for term in (data or {}).get("rewards") or [])


def _config_argument(argv: list[str]) -> Path | None:
    for arg in argv[1:]:
        if arg.endswith((".yaml", ".yml")) and not arg.startswith("--"):
            return Path(arg)
    return None


def _limiter_for(scorer: Any, rate: float) -> WhiteCircleEventLimiter:
    loop = asyncio.get_running_loop()
    limiter, bound_loop = getattr(scorer, "_comicloc_wc_limiter", (None, None))
    if limiter is None or bound_loop is not loop:
        limiter = WhiteCircleEventLimiter(rate, state_path=whitecircle_rate_state_path())
        scorer._comicloc_wc_limiter = (limiter, loop)
    return limiter


async def _check_many_paced(
    client: Any,
    chunk: list[Any],
    *,
    session: str,
    limiter: WhiteCircleEventLimiter,
    request_timeout: float,
    max_retries: int,
    wc: Any,
) -> Any:
    """Dispatch one chunk with every attempt (including retries) paced through ``limiter``."""
    no_retry_client = client.with_options(max_retries=0) if hasattr(client, "with_options") else client
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        await limiter.wait(len(chunk))
        try:
            async with asyncio.timeout(request_timeout):
                return await no_retry_client.events.check_many(chunk, external_session_id=session)
        except TimeoutError:
            last_exc = TimeoutError(f"POST /api/events exceeded its {request_timeout:g} s deadline")
        except wc.APIStatusError as exc:
            status = getattr(exc, "status_code", 0)
            last_exc = RuntimeError(f"POST /api/events answered {status}: {str(getattr(exc, 'message', exc))[:200]}")
            if status not in (408, 429, 500, 502, 503, 504):
                raise last_exc from None
        if attempt < max_retries:
            await asyncio.sleep(min(8.0, 0.5 * (2**attempt)))
    assert last_exc is not None
    raise last_exc from None


async def _score_one_with_rate_limit(scorer: Any, sample: Any, rate: float) -> Any:
    """Halo db5cca3f WhiteCircleScorer.score_one with every API attempt paced inside a 1.0s sliding window."""
    from halo.rewards.scorers import whitecircle as halo_wc
    from halo.rewards.scorers.base import ScoreResult

    session = uuid.uuid4().hex
    results: dict[str, Any] = {}
    try:
        events, policy_ids = halo_wc.conversation_events(sample, scorer.term.view)
        if not policy_ids:
            return ScoreResult(0.0, {scorer._key("flagged"): 0.0}, detail="empty completion")
        wc = halo_wc.require_whitecircle()
        client = scorer._connect()
        limiter = _limiter_for(scorer, rate)
        for start in range(0, len(events), halo_wc.MAX_EVENTS_PER_REQUEST):
            for chunk in whitecircle_rate_chunks(
                events[start : start + halo_wc.MAX_EVENTS_PER_REQUEST], max_batch=limiter.max_chunk
            ):
                batch = await _check_many_paced(
                    client,
                    chunk,
                    session=session,
                    limiter=limiter,
                    request_timeout=float(scorer.term.request_timeout),
                    max_retries=int(scorer.term.max_retries),
                    wc=wc,
                )
                results.update({result.event_id: result for result in batch.results})
        return scorer._verdict([results.get(event_id) for event_id in policy_ids])
    except Exception as e:  # noqa: BLE001 - matches Halo: every sample failure becomes a verdict-less ScoreResult
        return ScoreResult(None, error=scorer._failed("check", e))


def runtime_env_with_worker_hook(runtime_env: dict[str, Any] | None) -> dict[str, Any]:
    """A Ray runtime env whose workers install the scorer patch before any actor is scheduled.

    Environmental GRPO settles White Circle rewards inside Ray actor processes, not in the trainer process. Ray workers
    do not inherit this process's monkeypatches, so the hook is mandatory for the guard to be real rather than launch
    process decoration. The module string resolves because the launch mounts this repository and exports PYTHONPATH.
    """
    merged = dict(runtime_env or {})
    existing = merged.get("worker_process_setup_hook")
    if existing not in (None, RAY_WORKER_SETUP_HOOK):
        raise RuntimeError(
            f"Ray runtime_env already uses worker_process_setup_hook {existing!r}; compose it with "
            f"{RAY_WORKER_SETUP_HOOK} before enabling the ComicLoc White Circle guard"
        )
    merged["worker_process_setup_hook"] = RAY_WORKER_SETUP_HOOK
    return merged


def _install_ray_worker_hook() -> None:
    """Route Halo's ray.init kwargs through :func:`runtime_env_with_worker_hook` before async_rollouts imports them."""
    from halo.environments.rollouts import ray_actors

    original = ray_actors.ray_init_kwargs
    if getattr(original, "_comicloc_worker_hook_installed", False):
        return

    def ray_init_kwargs_with_guard(**overrides):
        overrides = dict(overrides)
        overrides["runtime_env"] = runtime_env_with_worker_hook(overrides.get("runtime_env"))
        return original(**overrides)

    ray_init_kwargs_with_guard._comicloc_worker_hook_installed = True
    ray_actors.ray_init_kwargs = ray_init_kwargs_with_guard
    async_rollouts = sys.modules.get("halo.trainers.grpo.environmental.async_rollouts")
    if async_rollouts is not None and getattr(async_rollouts, "ray_init_kwargs", None) is original:
        async_rollouts.ray_init_kwargs = ray_init_kwargs_with_guard


def _install_trainer_coverage_guard(minimum: float) -> bool:
    """Enforce verdict coverage directly in the trainer process before updating weights.

    Ray actor exceptions are caught and masked by Halo's rollout actors, so checking the shared
    coverage log in ``DistributedAsyncEnvironmentalGRPOTrainer._collect_and_score_rollouts`` guarantees a hard abort.
    """
    from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer

    original = DistributedAsyncEnvironmentalGRPOTrainer._collect_and_score_rollouts
    if getattr(original, "_comicloc_coverage_guard_installed", False):
        return True

    def _collect_and_score_rollouts_guarded(self, inputs):
        out = original(self, inputs)
        require_trainer_coverage_ok(minimum)
        return out

    _collect_and_score_rollouts_guarded._comicloc_coverage_guard_installed = True
    DistributedAsyncEnvironmentalGRPOTrainer._collect_and_score_rollouts = _collect_and_score_rollouts_guarded
    return True


def _patch_whitecircle_scorer(rate: float, minimum: float) -> bool:
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer

    if getattr(WhiteCircleScorer, "_comicloc_guard_installed", False):
        return True
    original_score = WhiteCircleScorer.score

    async def score_one(scorer, sample):
        return await _score_one_with_rate_limit(scorer, sample, rate)

    async def score(scorer, samples):
        results = await original_score(scorer, samples)
        record_verdict_coverage(results, minimum)
        require_verdict_coverage(results, minimum)
        return results

    WhiteCircleScorer.score_one = score_one
    WhiteCircleScorer.score = score
    WhiteCircleScorer._comicloc_guard_installed = True
    logger.info(
        "ComicLoc White Circle guard active: <=%s events/sec (1.0s sliding window), <=%s events/call, coverage >= %.2f",
        rate,
        min(WC_MAX_EVENTS_PER_CALL, max(1, int(math.floor(rate + 1e-9)))),
        minimum,
    )
    return True


def install_whitecircle_worker_guard(env: dict[str, str] | None = None) -> bool:
    """Ray worker-process setup hook: apply the same scorer patch inside every actor process."""
    rate, minimum = whitecircle_guard_settings(env)
    return _patch_whitecircle_scorer(rate, minimum)


def install_whitecircle_guard(config_path: Path | None, env: dict[str, str] | None = None) -> bool:
    """Install the rate and coverage guard when the training YAML configures a White Circle term."""
    if config_path is None or not config_uses_whitecircle(config_path):
        return False
    rate, minimum = whitecircle_guard_settings(env)
    reset_coverage_state(whitecircle_coverage_state_path(env))
    _install_ray_worker_hook()
    _install_trainer_coverage_guard(minimum)
    return _patch_whitecircle_scorer(rate, minimum)


def _load_halo_script(halo_root: Path):
    script = halo_root / "scripts" / "training" / "grpo" / "environmental.py"
    if not script.is_file():
        raise SystemExit(f"Halo's environmental GRPO script not found at {script}; set HALO_ROOT to the Halo checkout.")
    spec = importlib.util.spec_from_file_location("halo_environmental_grpo", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    halo_root = Path(os.environ.get("HALO_ROOT", "/workspace"))
    for path in (str(REPO_ROOT), str(halo_root)):
        if path not in sys.path:
            sys.path.insert(0, path)

    from halo.entrypoints.script import with_distributed_teardown
    from halo.environments.registry import get_registered_environments

    from comicloc.env.halo_env import register_comicloc_environment

    install_whitecircle_guard(_config_argument(sys.argv))
    register_comicloc_environment()
    if ENV_NAME not in get_registered_environments():
        raise SystemExit(f"register_comicloc_environment() did not register environment '{ENV_NAME}'")
    with_distributed_teardown(_load_halo_script(halo_root).main)()


if __name__ == "__main__":
    main()
