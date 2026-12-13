"""Round 4 frontier ``gpt-4.1`` best-of-N trajectory distillation -> ``Sinanxv/comicloc-sft-v4`` (train split only).

Every Pepper&Carrot ``train`` scene gets N live ``gpt-4.1`` rollouts through the frozen eval harness
(:func:`comicloc.eval.harness.run_conversations` + ``comicloc.env.tools``), each scored with BOTH
:func:`comicloc.eval.metrics.score_scene` and :func:`comicloc.env.rewards.compute_deterministic_reward`. The best
rollout is kept only when it passes a strict rejection gate (valid JSON, adequate, zero residual script, <= 5 turns,
full coverage, fit, glossary, per-scene ``comicloc_score``); otherwise the scene falls back to the clean 4-turn
:func:`comicloc.env.sft_builder.build_sft_conversation` gold row. Kept rows are upsampled with the second distinct
passing rollout first, then mixed with the top-critic R3 synthetic train scenes, ~12% train-only injection demos and
~12% general replay. ``validation.jsonl`` holds only ``val`` scenes. The whole train/val set is checked for 0%
scene- and bubble-level contamination against both frozen eval benchmarks before anything is written or pushed.

Raw API responses are cached in ``~/.cache/comicloc/distill_r4/cache/`` so reruns cost $0; large outputs live in
``~/.cache/comicloc/distill_r4/``. Only a compact manifest and contamination report are written to ``data/built-r4``.

    python scripts/distill_sft_v4.py --dry-run --limit 4          # mock teacher, no API, no push
    python scripts/distill_sft_v4.py --limit 3 --no-push           # live pilot on 3 scenes
    python scripts/distill_sft_v4.py --push-to-hub                 # full run + private push
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from comicloc.data.contamination import check_contamination
from comicloc.env.rewards import compute_deterministic_reward
from comicloc.env.sft_builder import build_sft_conversation, mix_replay
from comicloc.env.tools import TOOL_NAMES, TOOL_SCHEMAS
from comicloc.eval.backends import MockBackend, OpenAICompatBackend
from comicloc.eval.harness import Conversation, resolve_contract, run_conversations
from comicloc.eval.metrics import aggregate_run, score_scene
from comicloc.pipeline.build_all import (
    ROOT,
    _hf_card_header,
    general_replay_rows,
    make_adversarial_scene,
    read_jsonl,
    write_json,
    write_jsonl,
)
from comicloc.schema import ComicScene, LocalizationOutput, translation_adequacy

TEACHER_MODEL = "gpt-4.1"
OPENAI_BASE_URL = "https://api.openai.com/v1"
SEEDS = (101, 202)
MAX_TURNS = 6
SEED = 2026
REPO_NAME = "comicloc-sft-v4"
DEFAULT_NAMESPACE = "Sinanxv"

CACHE_ROOT = Path.home() / ".cache" / "comicloc" / "distill_r4"
DEFAULT_MANIFEST_DIR = ROOT / "data" / "built-r4"
PC_DIR = ROOT / "data" / "peppercarrot"
R3_DIR = ROOT / "data" / "synthetic_manhwa_r3"
EVAL_PATH = ROOT / "data" / "built" / "comicloc-scenes" / "eval.jsonl"
FRESH_EVAL_PATH = ROOT / "data" / "built" / "comicloc-scenes" / "fresh_eval.jsonl"
# Canonical-content SHA-256 prefixes (comicloc.eval.run_eval.load_scene_rows) of the two frozen benchmarks.
EXPECTED_EVAL_SHA = {"eval": "f3249dc8", "fresh_eval": "53b4ab08"}

# gpt-4.1 list prices, USD per 1M tokens.
PRICE_INPUT, PRICE_CACHED_INPUT, PRICE_OUTPUT = 2.00, 0.50, 8.00

SYNTH_TOTAL = 320
PC_SHARE_TARGET = 0.62
UPSAMPLE_RANGE = (1.5, 2.0)
ADVERSARIAL_FRACTION = 0.12
REPLAY_FRACTION = 0.12
MAX_MEAN_TURNS = 4.3

_RETRYABLE_HTTP = {429, 500, 502, 503, 504}


# --------------------------------------------------------------------------------------------------------------------
# Secrets: read from .env inside Python only, never printed
# --------------------------------------------------------------------------------------------------------------------


def load_env_secrets(path: Path = ROOT / ".env", names: Sequence[str] = ("OPENAI_API_KEY", "HF_TOKEN")) -> None:
    """Put the named ``.env`` values into ``os.environ`` (existing values win). Values are never echoed."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        if key in names and value.strip():
            os.environ.setdefault(key, value.strip().strip('"').strip("'"))


# --------------------------------------------------------------------------------------------------------------------
# Spend accounting + response cache
# --------------------------------------------------------------------------------------------------------------------


class BudgetExceeded(RuntimeError):
    """The lifetime OpenAI spend of this cache reached ``--max-spend-usd``; no new paid call is made."""


class FatalAPIError(RuntimeError):
    """Auth or quota failure: retrying cannot help, so the whole run stops."""


def usage_cost(usage: Mapping[str, Any] | None) -> float:
    """USD for one chat completion from its ``usage`` block (cached prompt tokens at the cached rate)."""
    usage = usage or {}
    prompt = int(usage.get("prompt_tokens") or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    return ((prompt - cached) * PRICE_INPUT + cached * PRICE_CACHED_INPUT + completion * PRICE_OUTPUT) / 1e6


class SpendMeter:
    """Thread-safe spend: ``prior`` (already in the cache from earlier runs) + ``new`` (this run)."""

    def __init__(self, max_spend_usd: float, prior_usd: float = 0.0):
        self.max_spend_usd = float(max_spend_usd)
        self.prior_usd = float(prior_usd)
        self.new_usd = 0.0
        self.paid_calls = 0
        self.cached_calls = 0
        self.tokens = Counter()
        self._lock = threading.Lock()

    @property
    def total_usd(self) -> float:
        return self.prior_usd + self.new_usd

    def ensure_room(self) -> None:
        with self._lock:
            if self.total_usd >= self.max_spend_usd:
                raise BudgetExceeded(f"spend ${self.total_usd:.2f} reached the ${self.max_spend_usd:.2f} cap")

    def add(self, usage: Mapping[str, Any] | None) -> float:
        cost = usage_cost(usage)
        with self._lock:
            self.new_usd += cost
            self.paid_calls += 1
            for k in ("prompt_tokens", "completion_tokens"):
                self.tokens[k] += int((usage or {}).get(k) or 0)
            self.tokens["cached_tokens"] += int(((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        return cost

    def hit(self) -> None:
        with self._lock:
            self.cached_calls += 1

    def summary(self) -> dict[str, Any]:
        return {
            "max_spend_usd": self.max_spend_usd,
            "prior_cached_spend_usd": round(self.prior_usd, 4),
            "this_run_spend_usd": round(self.new_usd, 4),
            "lifetime_spend_usd": round(self.total_usd, 4),
            "paid_calls_this_run": self.paid_calls,
            "cache_hits_this_run": self.cached_calls,
            "tokens_this_run": dict(self.tokens),
        }


class ResponseCache:
    """Append-only JSONL of ``{"key", "message", "usage", "cost_usd"}``; a later identical request is a free hit."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}
        if path.is_file():
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # a torn last line from a killed run
                    self._entries[rec["key"]] = rec

    @property
    def lifetime_cost(self) -> float:
        return sum(float(r.get("cost_usd") or 0.0) for r in self._entries.values())

    def get(self, key: str) -> dict[str, Any] | None:
        return self._entries.get(key)

    def put(self, key: str, message: dict[str, Any], usage: dict[str, Any] | None, cost: float) -> None:
        rec = {"key": key, "message": message, "usage": usage, "cost_usd": round(cost, 6), "ts": round(time.time(), 1)}
        with self._lock:
            self._entries[key] = rec
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def message_to_text(message: Mapping[str, Any]) -> str:
    """An OpenAI assistant message as the harness reads it: content plus ``<tool_call>`` blocks (same conversion as
    :class:`OpenAICompatBackend`)."""
    text = str(message.get("content") or "")
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = fn.get("arguments")
        text += "\n<tool_call>\n" + json.dumps({"name": fn.get("name"), "arguments": args}, ensure_ascii=False) + "\n</tool_call>"
    return text


Transport = Callable[[dict[str, Any]], dict[str, Any]]


class CachedOpenAIBackend(OpenAICompatBackend):
    """The harness's OpenAI-compatible backend plus a response cache, polite 429/5xx exponential backoff and a hard
    spend cap. ``transport`` (body -> response JSON) is injectable so tests never touch the network."""

    def __init__(
        self,
        cache: ResponseCache,
        meter: SpendMeter,
        *,
        model: str = TEACHER_MODEL,
        base_url: str = OPENAI_BASE_URL,
        temperature: float = 0.7,
        top_p: float = 0.8,
        max_new_tokens: int = 2048,
        max_retries: int = 8,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        super().__init__(model, base_url, temperature, top_p, max_new_tokens, timeout=180.0)
        self.cache, self.meter = cache, meter
        self.max_retries = max_retries
        self._transport = transport or self._http
        self._sleep = sleep
        self.name = f"distill:{model}"

    def request_body(self, conv: Conversation, seed: int) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": self._wire(conv.messages),
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_new_tokens,
            "seed": seed,
        }
        if conv.tools:
            body["tools"] = conv.tools
        return body

    @staticmethod
    def cache_key(body: Mapping[str, Any]) -> str:
        return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def _http(self, body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())

    def _post_with_backoff(self, body: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(self.max_retries + 1):
            try:
                return self._transport(body)
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", "replace")[:500]
                except OSError:
                    detail = ""
                if exc.code in (401, 403) or "insufficient_quota" in detail:
                    raise FatalAPIError(f"OpenAI HTTP {exc.code}: {detail[:200]}") from None
                if exc.code not in _RETRYABLE_HTTP or attempt == self.max_retries:
                    raise RuntimeError(f"OpenAI HTTP {exc.code}: {detail[:200]}") from None
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                delay = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else 0.0
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt == self.max_retries:
                    raise RuntimeError(f"OpenAI network error: {type(exc).__name__}") from None
                delay = 0.0
            self._sleep(max(delay, min(60.0, 2.0 ** attempt + random.random())))
        raise RuntimeError("unreachable")

    def _one(self, conv: Conversation, seed: int) -> str:
        body = self.request_body(conv, seed)
        key = self.cache_key(body)
        hit = self.cache.get(key)
        if hit is not None:
            self.meter.hit()
            return message_to_text(hit["message"])
        self.meter.ensure_room()
        data = self._post_with_backoff(body)
        message = data["choices"][0]["message"]
        message = {"content": message.get("content"), "tool_calls": message.get("tool_calls") or []}
        usage = data.get("usage") or {}
        cost = self.meter.add(usage)
        self.cache.put(key, message, usage, cost)
        return message_to_text(message)

    def generate(self, convs: list[Conversation], seed: int) -> list[str]:
        # Each distillation job is one scene; parallelism lives in run_rollouts.
        return [self._one(c, seed) for c in convs]


# --------------------------------------------------------------------------------------------------------------------
# Harness transcript -> Halo SFT schema, scoring, rejection gate
# --------------------------------------------------------------------------------------------------------------------


def to_sft_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Harness messages in the exact ``sft_builder`` schema: sequential ``call_N`` ids, ``type: function``,
    JSON-string ``arguments``, tool messages with ``tool_call_id``/``name``/``content``, bare final JSON."""
    out: list[dict[str, Any]] = []
    id_map: dict[str, str] = {}
    for m in messages:
        role = m["role"]
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                new_id = f"call_{len(id_map)}"
                id_map[tc["id"]] = new_id
                args = tc["function"].get("arguments")
                args_str = args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False)
                calls.append({"id": new_id, "type": "function",
                              "function": {"name": str(tc["function"]["name"]), "arguments": args_str}})
            out.append({"role": "assistant", "content": str(m.get("content") or ""), "tool_calls": calls})
        elif role == "tool":
            out.append({"role": "tool", "tool_call_id": id_map[m["tool_call_id"]], "name": str(m.get("name")),
                        "content": str(m.get("content") or "")})
        elif role == "assistant":
            out.append({"role": "assistant", "content": str(m.get("content") or "").strip()})
        else:
            out.append({"role": role, "content": str(m.get("content") or "")})
    return out


def validate_sft_row(row: Mapping[str, Any]) -> list[str]:
    """Schema errors against the ``sft_builder`` tool-calling contract; ``[]`` when the row is well-formed."""
    errors: list[str] = []
    msgs = row.get("messages") or []
    if row.get("tools") != TOOL_SCHEMAS:
        errors.append("tools_not_TOOL_SCHEMAS")
    if len(msgs) < 3 or msgs[0].get("role") != "system" or msgs[1].get("role") != "user":
        return errors + ["must_start_system_user"]
    allowed = {"system": {"role", "content"}, "user": {"role", "content"},
               "assistant": {"role", "content", "tool_calls"}, "tool": {"role", "tool_call_id", "name", "content"}}
    pending: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    for i, m in enumerate(msgs):
        role = m.get("role")
        if role not in allowed or set(m) - allowed[role]:
            errors.append(f"msg{i}_bad_keys")
            continue
        if not isinstance(m.get("content"), str):
            errors.append(f"msg{i}_content_not_str")
        if i >= 2 and role in ("system", "user"):
            errors.append(f"msg{i}_unexpected_{role}")
        if role == "assistant" and m.get("tool_calls"):
            if pending:
                errors.append(f"msg{i}_unanswered_calls")
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                if set(tc) != {"id", "type", "function"} or tc.get("type") != "function" or set(fn) != {"name", "arguments"}:
                    errors.append(f"msg{i}_tool_call_shape")
                    continue
                if fn["name"] not in TOOL_NAMES:
                    errors.append(f"msg{i}_unknown_tool")
                if not isinstance(fn["arguments"], str):
                    errors.append(f"msg{i}_arguments_not_json_string")
                else:
                    try:
                        if not isinstance(json.loads(fn["arguments"]), dict):
                            errors.append(f"msg{i}_arguments_not_object")
                    except json.JSONDecodeError:
                        errors.append(f"msg{i}_arguments_invalid_json")
                if tc["id"] in seen_ids:
                    errors.append(f"msg{i}_duplicate_call_id")
                seen_ids.add(tc["id"])
                pending.append((tc["id"], fn["name"]))
        elif role == "tool":
            if not pending or pending[0] != (m["tool_call_id"], m["name"]):
                errors.append(f"msg{i}_tool_message_out_of_order")
            else:
                pending.pop(0)
    if pending:
        errors.append("unanswered_tool_calls")
    last = msgs[-1]
    if last.get("role") != "assistant" or last.get("tool_calls"):
        errors.append("last_not_final_assistant")
    else:
        _, parse_errors = LocalizationOutput.parse(last.get("content", ""), strict=True)
        if parse_errors:
            errors.append("final_not_strict_json")
    return errors


def assistant_turns(row: Mapping[str, Any]) -> int:
    return sum(1 for m in row.get("messages", []) if m.get("role") == "assistant")


@dataclass(frozen=True)
class Gate:
    max_turns: int = 5
    min_tool_calls: int = 1
    min_bubble_coverage: float = 0.95
    min_bubble_fit: float = 0.85
    min_glossary: float = 0.90
    min_comicloc_score: float = 0.72


GATE = Gate()


@dataclass
class Rollout:
    scene_id: str
    seed: int
    status: str = "ok"  # ok | error | budget_skipped
    error: str | None = None
    turns: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    dropped_tool_calls: int = 0
    json_valid: bool = False
    adequacy: bool = False
    zero_residual: bool = False
    bubble_coverage: float = 0.0
    sfx_coverage: float | None = None
    bubble_fit: float = 0.0
    glossary_consistency: float | None = None
    chrf_pp: float | None = None
    comicloc_score: float = 0.0
    reward_composite: float = 0.0
    reward_gates: list[str] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if k != "messages"}


def gate_failures(r: Rollout, gate: Gate = GATE) -> list[str]:
    """Every rejection reason (``[]`` == keep). Beyond the stated gate, tool errors/dropped calls reject (the student
    must never learn a call the env refuses) and so does a tool-free answer (every row demonstrates the agent loop)."""
    fails = []
    if r.status != "ok":
        fails.append(r.status)
    if not r.json_valid:
        fails.append("json_invalid")
    if not r.adequacy:
        fails.append("inadequate")
    if not r.zero_residual:
        fails.append("residual_script")
    if r.turns > gate.max_turns:
        fails.append("turn_bloat")
    if r.bubble_coverage < gate.min_bubble_coverage:
        fails.append("coverage")
    if r.bubble_fit < gate.min_bubble_fit:
        fails.append("bubble_fit")
    if r.glossary_consistency is not None and r.glossary_consistency < gate.min_glossary:
        fails.append("glossary")
    if r.comicloc_score < gate.min_comicloc_score:
        fails.append("comicloc_score")
    if r.tool_errors or r.dropped_tool_calls:
        fails.append("tool_errors")
    if r.status == "ok" and r.tool_calls < gate.min_tool_calls:
        fails.append("no_tool_use")
    if r.reward_gates:
        fails.append("reward_gate")
    if r.messages and validate_sft_row({"messages": r.messages, "tools": TOOL_SCHEMAS}):
        fails.append("schema")
    return fails


def passes_gate(r: Rollout, gate: Gate = GATE) -> bool:
    return not gate_failures(r, gate)


def rank_key(r: Rollout) -> tuple[float, float, int, int]:
    return (r.comicloc_score, r.reward_composite, -r.turns, -r.seed)


def score_rollout(scene: ComicScene, conv: Conversation, seed: int, *, max_turns: int = MAX_TURNS) -> Rollout:
    """Score one finished harness conversation with the frozen eval metrics and the deterministic env reward."""
    sft_messages = to_sft_messages(conv.messages)
    score = score_scene(scene, conv.final_text, trajectory=conv.messages)
    run = aggregate_run([score])
    out, _ = LocalizationOutput.parse(conv.final_text, strict=True) if conv.final_text is not None else (None, [])
    texts = {t.id: t.text_en for t in [*out.translations, *out.sfx_translations]} if out else {}
    adequate = bool(out) and translation_adequacy(scene, texts).adequate
    reward = compute_deterministic_reward(scene, sft_messages, conv.final_text, max_turns=max_turns)
    return Rollout(
        scene_id=scene.scene_id,
        seed=seed,
        turns=conv.turns,
        tool_calls=conv.tool_calls,
        tool_errors=conv.tool_errors,
        dropped_tool_calls=int(conv.meta.get("dropped_tool_calls", 0)),
        json_valid=score.json_valid,
        adequacy=adequate,
        zero_residual=score.zero_residual,
        bubble_coverage=score.bubble_coverage,
        sfx_coverage=score.sfx_coverage,
        bubble_fit=score.bubble_fit,
        glossary_consistency=score.glossary_consistency,
        chrf_pp=run.get("chrf_pp"),
        comicloc_score=float(run["comicloc_score"]),
        reward_composite=float(reward.composite),
        reward_gates=list(reward.gates),
        messages=sft_messages if conv.final_text is not None else [],
    )


def run_rollouts(
    backend: Any,
    scenes: Sequence[ComicScene],
    seeds: Sequence[int],
    *,
    max_turns: int = MAX_TURNS,
    concurrency: int = 6,
    log: Callable[[str], None] = print,
) -> list[Rollout]:
    """One harness rollout per (scene, seed), ``concurrency`` jobs at a time. A budget or fatal API stop marks every
    job not yet run ``budget_skipped``/``error`` instead of crashing, so the gold fallback still covers them."""
    contract = resolve_contract("env")
    jobs = [(scene, seed) for seed in seeds for scene in scenes]
    stop = threading.Event()
    stop_reason: list[str] = []
    done = Counter()
    lock = threading.Lock()

    def job(item: tuple[ComicScene, int]) -> Rollout:
        scene, seed = item
        if stop.is_set():
            return Rollout(scene.scene_id, seed, status="budget_skipped", error=stop_reason[0] if stop_reason else None)
        try:
            (conv,) = run_conversations(backend, [scene], seed, max_turns=max_turns, contract=contract)
            r = score_rollout(scene, conv, seed, max_turns=max_turns)
        except BudgetExceeded as exc:
            stop_reason.append(str(exc))
            stop.set()
            r = Rollout(scene.scene_id, seed, status="budget_skipped", error=str(exc))
        except FatalAPIError as exc:
            stop_reason.append(str(exc))
            stop.set()
            r = Rollout(scene.scene_id, seed, status="error", error=str(exc)[:200])
        except Exception as exc:  # noqa: BLE001 - one bad scene (e.g. a non-retryable 400) must not sink the run
            r = Rollout(scene.scene_id, seed, status="error", error=f"{type(exc).__name__}: {str(exc)[:200]}")
        with lock:
            done["n"] += 1
            done["pass"] += passes_gate(r)
            if done["n"] % 25 == 0 or done["n"] == len(jobs):
                spend = getattr(getattr(backend, "meter", None), "total_usd", 0.0)
                log(f"[distill] {done['n']}/{len(jobs)} rollouts, {done['pass']} pass gate, lifetime spend ${spend:.2f}")
        return r

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        return list(pool.map(job, jobs))


# --------------------------------------------------------------------------------------------------------------------
# Rows
# --------------------------------------------------------------------------------------------------------------------


def _row_meta(scene: ComicScene) -> dict[str, Any]:
    return {
        "scene_id": scene.scene_id,
        "episode_id": scene.episode_id,
        "source": scene.source,
        "license": scene.license,
        "attribution": scene.attribution,
        "generator_model": scene.generator_model,
        "generation_prompt_version": scene.generation_prompt_version,
    }


def distilled_row(scene: ComicScene, r: Rollout, *, copy_index: int = 0, teacher: str = TEACHER_MODEL) -> dict[str, Any]:
    return {
        "messages": r.messages,
        "tools": TOOL_SCHEMAS,
        **_row_meta(scene),
        "row_type": "comicloc",
        "sft_demo": "distilled_gpt41",
        "distill_source": teacher,
        "teacher_seed": r.seed,
        "teacher_comicloc_score": round(r.comicloc_score, 4),
        "upsample_copy": copy_index,
        "sft_round": 4,
    }


def gold_row(scene: ComicScene, *, distill_source: str = "gold_fallback") -> dict[str, Any] | None:
    row = build_sft_conversation(scene, enable_continuity_repair=False)
    if row is None:
        return None
    row.update(distill_source=distill_source, teacher_seed=None, teacher_comicloc_score=None, upsample_copy=0,
               sft_round=4)
    return row


def critic_score(row: Mapping[str, Any], episode_scores: Mapping[str, float]) -> float:
    critic = (row.get("extra") or {}).get("critic") or {}
    score = critic.get("ensemble_mean")
    if isinstance(score, (int, float)):
        return float(score)
    return float(episode_scores.get(str(row.get("episode_id")), 0.0))


def select_synthetic(rows: Sequence[Mapping[str, Any]], total: int = SYNTH_TOTAL,
                     episode_scores: Mapping[str, float] | None = None) -> list[dict[str, Any]]:
    """The ``total`` highest-critic-score train scenes, split evenly over ko/zh/ja (remainder to the first langs)."""
    episode_scores = episode_scores or {}
    by_lang: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("split") != "train":
            raise ValueError(f"{r.get('scene_id')}: only train scenes may be distilled")
        by_lang[str(r.get("source_lang"))].append(r)
    langs = ("ko", "zh", "ja")
    quota = {lang: total // 3 + (1 if i < total % 3 else 0) for i, lang in enumerate(langs)}
    out: list[dict[str, Any]] = []
    for lang in langs:
        pool = sorted(
            by_lang.get(lang, []),
            key=lambda r: (-critic_score(r, episode_scores), -len(r.get("sfx") or []),
                           -len(r.get("glossary_seed") or {}), str(r.get("scene_id"))),
        )
        out.extend(dict(r) for r in pool[: quota[lang]])
    return out


def upsample_plan(n_pc_rows: int, n_kept: int, n_synth: int, *, share: float = PC_SHARE_TARGET,
                  factor_range: tuple[float, float] = UPSAMPLE_RANGE) -> int:
    """Extra distilled copies: enough to bring Pepper&Carrot to ``share`` of the comic rows, clamped so the kept rows
    are upsampled ``factor_range`` x (1.5x-2x)."""
    if n_kept == 0:
        return 0
    want = round(share / (1.0 - share) * n_synth) - n_pc_rows
    lo, hi = math.ceil((factor_range[0] - 1.0) * n_kept), math.floor((factor_range[1] - 1.0) * n_kept)
    return max(lo, min(hi, want))


def assemble_pc_rows(
    pc_scenes: Sequence[ComicScene],
    rollouts: Sequence[Rollout],
    n_synth: int,
    *,
    gate: Gate = GATE,
    teacher: str = TEACHER_MODEL,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Best passing rollout per scene (else gold), plus upsampled copies of the top kept scenes. Second distinct
    passing rollouts are used for copies before exact duplicates."""
    by_scene: dict[str, list[Rollout]] = defaultdict(list)
    for r in rollouts:
        by_scene[r.scene_id].append(r)
    rows: list[dict[str, Any]] = []
    kept: list[tuple[ComicScene, list[Rollout]]] = []
    fail_reasons: Counter[str] = Counter()
    for scene in pc_scenes:
        cands = by_scene.get(scene.scene_id, [])
        for r in cands:
            fail_reasons.update(gate_failures(r, gate))
        passing = sorted((r for r in cands if passes_gate(r, gate)), key=rank_key, reverse=True)
        if passing:
            rows.append(distilled_row(scene, passing[0], teacher=teacher))
            kept.append((scene, passing))
        else:
            row = gold_row(scene)
            if row is not None:
                rows.append(row)
            else:
                fail_reasons["scene_dropped_no_reference"] += 1
    n_extra = upsample_plan(len(rows), len(kept), n_synth)
    ranked = sorted(kept, key=lambda sp: rank_key(sp[1][0]), reverse=True)
    second = [(s, p[1]) for s, p in ranked if len(p) > 1]
    dupes = [(s, p[0]) for s, p in ranked]
    extra: list[dict[str, Any]] = []
    for scene, r in second[:n_extra]:
        extra.append(distilled_row(scene, r, copy_index=1, teacher=teacher))
    for scene, r in dupes[: max(0, n_extra - len(extra))]:
        extra.append(distilled_row(scene, r, copy_index=1, teacher=teacher))
    distilled_scores = [rank_key(p[0])[0] for _, p in kept]
    stats = {
        "pc_scenes": len(pc_scenes),
        "rollouts": len(rollouts),
        "rollouts_ok": sum(r.status == "ok" for r in rollouts),
        "rollouts_budget_skipped": sum(r.status == "budget_skipped" for r in rollouts),
        "rollouts_error": sum(r.status == "error" for r in rollouts),
        "rollouts_passing_gate": sum(passes_gate(r, gate) for r in rollouts),
        "scenes_distilled": len(kept),
        "scenes_gold_fallback": len(rows) - len(kept),
        "scenes_dropped_no_reference": fail_reasons.pop("scene_dropped_no_reference", 0),
        "scenes_with_two_passing": len(second),
        "upsample_extra_rows": len(extra),
        "upsample_extra_distinct_trajectories": min(len(second), n_extra),
        "upsample_factor_on_kept": round((len(kept) + len(extra)) / len(kept), 3) if kept else 0.0,
        "mean_distilled_comicloc_score": round(sum(distilled_scores) / len(distilled_scores), 4) if kept else None,
        "mean_rollout_comicloc_score": round(
            sum(r.comicloc_score for r in rollouts if r.status == "ok") / max(1, sum(r.status == "ok" for r in rollouts)), 4),
        "mean_distilled_turns": round(sum(p[0].turns for _, p in kept) / len(kept), 3) if kept else None,
        "gate_failure_reasons": dict(fail_reasons.most_common()),
    }
    return rows + extra, stats


def adversarial_scenes(source_rows: Sequence[Mapping[str, Any]], count: int, seed: int) -> list[ComicScene]:
    """Train-only prompt-injection scenes: an injected bubble on ``count`` sampled train scenes."""
    rng = random.Random(f"comicloc-sft-v4-injection|{seed}")
    unique = list({str(r["scene_id"]): r for r in source_rows}.values())
    return [ComicScene.from_dict(make_adversarial_scene(raw, index, seed))
            for index, raw in enumerate(rng.sample(unique, min(count, len(unique))), 1)]


def adversarial_rows(scenes: Sequence[ComicScene]) -> list[dict[str, Any]]:
    """Clean 4-turn gold rows for the injection scenes (faithful translation of the injected line)."""
    out: list[dict[str, Any]] = []
    for scene in scenes:
        row = gold_row(scene, distill_source="gold_injection")
        if row is not None:
            row["row_type"] = "adversarial_injection_train"
            out.append(row)
    return out


def replay_mix(rows: list[dict[str, Any]], seed: int, fraction: float = REPLAY_FRACTION) -> list[dict[str, Any]]:
    need = round(len(rows) * fraction / (1.0 - fraction))
    mixed = mix_replay(rows, general_replay_rows(count=max(96, need), seed=seed), fraction, seed)
    for r in mixed:
        if r.get("row_type") == "replay":
            r["tools"] = []
    return mixed


def row_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    comic = [r for r in rows if r.get("row_type") in ("comicloc", "adversarial_injection_train")]
    turns = [assistant_turns(r) for r in comic]
    total = len(rows) or 1
    pc = sum(1 for r in rows if r.get("row_type") == "comicloc" and r.get("source") == "peppercarrot")
    synth = sum(1 for r in rows if r.get("row_type") == "comicloc" and r.get("source") != "peppercarrot")
    return {
        "rows": len(rows),
        "by_row_type": dict(Counter(str(r.get("row_type")) for r in rows)),
        "by_distill_source": dict(Counter(str(r.get("distill_source")) for r in rows if r.get("row_type") != "replay")),
        "pc_rows": pc,
        "synthetic_rows": synth,
        "pc_share_of_comic": round(pc / max(1, pc + synth), 4),
        "adversarial_share": round(sum(r.get("row_type") == "adversarial_injection_train" for r in rows) / total, 4),
        "replay_share": round(sum(r.get("row_type") == "replay" for r in rows) / total, 4),
        "mean_turns": round(sum(turns) / len(turns), 3) if turns else 0.0,
        "max_turns": max(turns, default=0),
        "turn_histogram": dict(sorted(Counter(turns).items())),
    }


# --------------------------------------------------------------------------------------------------------------------
# Contamination
# --------------------------------------------------------------------------------------------------------------------


def canonical_sha(rows: Sequence[Mapping[str, Any]]) -> str:
    """Same digest as ``comicloc.eval.run_eval.load_scene_rows``."""
    return hashlib.sha256("\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows).encode()).hexdigest()


def _compact(report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "compared": report["compared"],
        "exact": len(report["exact"]),
        "near": len(report["near"]),
        "episode_leaks": len(report["episode_leaks"]),
        "english_exact": len(report["english_exact"]),
        "english_near": len(report["english_near"]),
    }


def contamination_gate(
    train_scenes: Sequence[ComicScene],
    val_scenes: Sequence[ComicScene],
    protected: Mapping[str, Sequence[ComicScene]],
) -> dict[str, Any]:
    """Scene + bubble checks of train vs (val + every protected set) and val vs every protected set. Raises on any
    exact, near or episode leak."""
    checks = {
        "train_vs_val_eval_fresh": ({"train": list(train_scenes)}, {"val": list(val_scenes), **protected}),
        "val_vs_eval_fresh": ({"val": list(val_scenes)}, dict(protected)),
    }
    report: dict[str, Any] = {}
    leaks = 0
    for name, (ref, prot) in checks.items():
        for level in ("scene", "bubble"):
            r = check_contamination(ref, prot, level=level, threshold=0.8).to_dict()
            report[f"{name}/{level}"] = _compact(r)
            leaks += len(r["exact"]) + len(r["near"]) + len(r["episode_leaks"])
    report["leaks"] = leaks
    report["clean"] = leaks == 0
    if leaks:
        raise RuntimeError(f"contamination gate failed: {json.dumps(report)}")
    return report


# --------------------------------------------------------------------------------------------------------------------
# Hub
# --------------------------------------------------------------------------------------------------------------------


def push_private(folder: Path, repo_id: str) -> dict[str, Any]:
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is required to push")
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    api.update_repo_settings(repo_id, repo_type="dataset", private=True)
    commit = api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="dataset",
                               commit_message="comicloc-sft-v4: gpt-4.1 best-of-N distillation (train split only)")
    info = api.dataset_info(repo_id)
    if info.private is not True:
        raise RuntimeError(f"{repo_id} is not private after push")
    return {"repo_id": repo_id, "private": bool(info.private), "sha": info.sha,
            "commit": getattr(commit, "oid", None)}


def readme(counts: Mapping[str, int], stats: Mapping[str, Any], distill: Mapping[str, Any]) -> str:
    return _hf_card_header("ComicLoc SFT v4", ["cc-by-4.0", "apache-2.0"], ["ko", "zh", "ja", "en"]) + f"""
Round 4 tool-use SFT conversations for the **White Circle Halo Competition** ComicLoc-Agent entry: frontier
`gpt-4.1` best-of-{len(SEEDS)} trajectory distillation on the Pepper&Carrot **train split only**.

- Every Pepper&Carrot train scene got {len(SEEDS)} live `gpt-4.1` rollouts (seeds {", ".join(map(str, SEEDS))},
  `max_turns={MAX_TURNS}`) through the frozen eval harness and the real `comicloc.env.tools`, scored with
  `comicloc.eval.metrics.score_scene` and `comicloc.env.rewards.compute_deterministic_reward`.
- The best rollout was kept only if it passed a strict gate: valid strict JSON, adequate, zero residual script,
  <= {GATE.max_turns} turns, coverage >= {GATE.min_bubble_coverage}, fit >= {GATE.min_bubble_fit}, glossary >=
  {GATE.min_glossary} (when applicable), per-scene comicloc_score >= {GATE.min_comicloc_score}, >= 1 tool call and
  no tool errors.
  {distill.get("scenes_distilled", 0)} scenes kept a distilled trajectory; {distill.get("scenes_gold_fallback", 0)}
  fell back to the clean 4-turn `build_sft_conversation` gold row.
- Kept rows upsampled {distill.get("upsample_factor_on_kept", 0)}x (second distinct passing trajectory first), mixed
  with the {stats.get("synthetic_rows", 0)} top-critic R3 synthetic ko/zh/ja train scenes (gold rows), ~12% train-only
  prompt-injection demos and ~12% general replay. Mean assistant turns: {stats.get("mean_turns")}.

Rows: `{{"messages": [...], "tools": [...]}}` in the same Qwen3 tool-calling schema as `comicloc.env.sft_builder`
(`conversation_field: messages`, `tools_field: tools`). Validation rows are `val` scenes only.
Verified 0% scene- and bubble-level contamination against both frozen benchmarks (`eval.jsonl`, `fresh_eval.jsonl`).

## Attribution

Pepper&Carrot scenes are CC BY 4.0: David Revoy & Pepper&Carrot contributors (https://www.peppercarrot.com, CC BY 4.0).
Synthetic rows are Apache-2.0 and carry generator provenance in their metadata.

## Files

- `train.jsonl`: {counts.get("train", 0)} rows
- `validation.jsonl`: {counts.get("validation", 0)} rows
"""


# --------------------------------------------------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------------------------------------------------


def _load(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path)


def load_inputs(pc_dir: Path = PC_DIR, r3_dir: Path = R3_DIR) -> dict[str, list[dict[str, Any]]]:
    rows = {
        "pc_train": _load(pc_dir / "train.jsonl"),
        "pc_val": _load(pc_dir / "val.jsonl"),
        "r3_train": _load(r3_dir / "train.jsonl"),
        "r3_val": _load(r3_dir / "val.jsonl"),
    }
    for name, split in (("pc_train", "train"), ("r3_train", "train"), ("pc_val", "val"), ("r3_val", "val")):
        bad = [r["scene_id"] for r in rows[name] if r.get("split") != split]
        if bad:
            raise ValueError(f"{name} has non-{split} rows: {bad[:5]}")
    return rows


def _episode_scores(path: Path = R3_DIR / "openrouter_critic_report.json") -> dict[str, float]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(e["episode_id"]): float(e.get("ensemble_mean") or 0.0) for e in data.get("episodes", [])
            if e.get("episode_id")}


def build(args: argparse.Namespace, *, backend: Any = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    dry = bool(args.dry_run)
    out_root = Path(args.out_dir)
    dataset_dir = out_root / REPO_NAME
    manifest_dir = Path(args.manifest_dir) if args.manifest_dir else (out_root if dry else DEFAULT_MANIFEST_DIR)

    # 0. Frozen benchmarks: verify they are the exact files the leaderboard numbers were computed on.
    eval_rows, fresh_rows = _load(Path(args.eval_file)), _load(Path(args.fresh_eval_file))
    shas = {"eval": canonical_sha(eval_rows)[:8], "fresh_eval": canonical_sha(fresh_rows)[:8]}
    if not args.skip_sha_check and shas != EXPECTED_EVAL_SHA:
        raise RuntimeError(f"frozen benchmark hash mismatch: {shas} != {EXPECTED_EVAL_SHA}")
    eval_ids = {str(r["scene_id"]) for r in eval_rows} | {str(r["scene_id"]) for r in fresh_rows}

    inputs = load_inputs(Path(args.pc_dir), Path(args.r3_dir))
    val_ids = {str(r["scene_id"]) for r in inputs["pc_val"] + inputs["r3_val"]}
    pc_rows = inputs["pc_train"][: args.limit] if args.limit else inputs["pc_train"]
    synth_raw = select_synthetic(inputs["r3_train"], args.synth_total, _episode_scores(Path(args.r3_dir) / "openrouter_critic_report.json"))
    leaked_ids = sorted(({str(r["scene_id"]) for r in pc_rows + synth_raw}) & (val_ids | eval_ids))
    if leaked_ids:
        raise RuntimeError(f"train inputs overlap val/eval ids: {leaked_ids[:5]}")
    pc_scenes = [ComicScene.from_dict(r) for r in pc_rows]

    # 1. Teacher rollouts.
    meter = None
    if backend is None:
        if dry:
            backend = MockBackend("trained")
        else:
            load_env_secrets()
            if not os.environ.get("OPENAI_API_KEY"):
                raise RuntimeError("OPENAI_API_KEY missing from .env")
            cache = ResponseCache(out_root / "cache" / "responses.jsonl")
            meter = SpendMeter(args.max_spend_usd, prior_usd=cache.lifetime_cost)
            if meter.total_usd >= meter.max_spend_usd:
                log(f"[distill] cache lifetime spend already ${meter.total_usd:.2f} >= cap; cached responses only")
            backend = CachedOpenAIBackend(cache, meter, temperature=args.temperature, top_p=args.top_p,
                                          max_new_tokens=args.max_new_tokens)
    else:
        meter = getattr(backend, "meter", None)
    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
    t0 = time.time()
    rollouts = run_rollouts(backend, pc_scenes, seeds, max_turns=args.max_turns, concurrency=args.concurrency, log=log)
    rollout_path = out_root / ("rollouts_dry.jsonl" if dry else "rollouts.jsonl")
    write_jsonl(rollout_path, [{**r.summary(), "passes_gate": passes_gate(r), "gate_failures": gate_failures(r),
                                "messages": r.messages} for r in rollouts])

    # 2. Rows.
    synth_scenes = [ComicScene.from_dict(r) for r in synth_raw]
    synth_rows = [row for row in (gold_row(s, distill_source="gold_r3_synthetic") for s in synth_scenes) if row]
    pc_sft, distill_stats = assemble_pc_rows(pc_scenes, rollouts, len(synth_rows),
                                             teacher="mock:trained" if dry else TEACHER_MODEL)
    comic = pc_sft + synth_rows
    adv_count = round(len(comic) * args.adversarial_fraction / (1.0 - args.adversarial_fraction - args.replay_fraction))
    adv_scenes = adversarial_scenes(pc_rows + synth_raw, adv_count, args.seed)
    train = replay_mix(comic + adversarial_rows(adv_scenes), args.seed, args.replay_fraction)
    val_scenes = [ComicScene.from_dict(r) for r in inputs["pc_val"] + inputs["r3_val"]]
    val = [row for row in (gold_row(s, distill_source="gold_val") for s in val_scenes) if row]

    schema_errors = Counter(e for r in train + val if r.get("row_type") != "replay" for e in validate_sft_row(r))
    if schema_errors:
        raise RuntimeError(f"SFT schema errors: {dict(schema_errors)}")
    stats = row_stats(train)
    if stats["mean_turns"] > MAX_MEAN_TURNS:
        log(f"[distill] WARNING mean_turns {stats['mean_turns']} > {MAX_MEAN_TURNS}")

    # 3. Contamination gate over every scene a train/val row came from (adversarial scenes included).
    train_scene_objs = pc_scenes + synth_scenes + adv_scenes
    protected = {"eval": [ComicScene.from_dict(r) for r in eval_rows],
                 "fresh_eval": [ComicScene.from_dict(r) for r in fresh_rows]}
    contamination = contamination_gate(train_scene_objs, val_scenes, protected)
    contamination_report = {
        "eval_file": str(Path(args.eval_file).relative_to(ROOT)) if Path(args.eval_file).is_relative_to(ROOT) else str(args.eval_file),
        "fresh_eval_file": str(Path(args.fresh_eval_file).relative_to(ROOT)) if Path(args.fresh_eval_file).is_relative_to(ROOT) else str(args.fresh_eval_file),
        "canonical_sha256_prefix": shas,
        "n_eval": len(eval_rows),
        "n_fresh_eval": len(fresh_rows),
        "n_train_scenes_checked": len(train_scene_objs),
        "n_val_scenes_checked": len(val_scenes),
        "threshold": 0.8,
        **contamination,
    }

    # 4. Write + push.
    counts = {"train": write_jsonl(dataset_dir / "train.jsonl", train),
              "validation": write_jsonl(dataset_dir / "validation.jsonl", val)}
    (dataset_dir / "README.md").write_text(readme(counts, stats, distill_stats), encoding="utf-8")
    manifest: dict[str, Any] = {
        "round": 4,
        "dataset": f"{args.namespace}/{REPO_NAME}",
        "dry_run": dry,
        "teacher": "mock:trained" if dry else TEACHER_MODEL,
        "seeds": seeds,
        "max_turns": args.max_turns,
        "generation": {"temperature": args.temperature, "top_p": args.top_p, "max_new_tokens": args.max_new_tokens},
        "gate": asdict(GATE),
        "inputs": {"pc_train_scenes": len(pc_rows), "r3_synthetic_selected": len(synth_raw),
                   "r3_synthetic_by_lang": dict(Counter(str(r["source_lang"]) for r in synth_raw)),
                   "val_scenes": len(val_scenes), "splits_used_for_rollouts": ["train"]},
        "distill": distill_stats,
        "train_stats": stats,
        "counts": counts,
        "spend": meter.summary() if meter else {"lifetime_spend_usd": 0.0, "this_run_spend_usd": 0.0},
        "rollout_wall_seconds": round(time.time() - t0, 1),
        "contamination_clean": contamination["clean"],
        "artifacts_dir": str(dataset_dir).replace(str(Path.home()), "~"),
    }
    if args.push_to_hub and not dry:
        manifest["hub"] = push_private(dataset_dir, f"{args.namespace}/{REPO_NAME}")
    write_json(manifest_dir / ("distill_manifest.json"), manifest)
    write_json(manifest_dir / ("distill_contamination_report.json"), contamination_report)
    return manifest


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Round 4 gpt-4.1 best-of-N distillation -> comicloc-sft-v4 (train only)")
    ap.add_argument("--dry-run", action="store_true", help="mock teacher, no API calls, no push, writes under --out-dir")
    ap.add_argument("--limit", type=int, default=0, help="only the first N Pepper&Carrot train scenes (pilot)")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--max-turns", type=int, default=MAX_TURNS)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--max-spend-usd", type=float, default=35.0)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--synth-total", type=int, default=SYNTH_TOTAL)
    ap.add_argument("--adversarial-fraction", type=float, default=ADVERSARIAL_FRACTION)
    ap.add_argument("--replay-fraction", type=float, default=REPLAY_FRACTION)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--pc-dir", default=str(PC_DIR))
    ap.add_argument("--r3-dir", default=str(R3_DIR))
    ap.add_argument("--eval-file", default=str(EVAL_PATH))
    ap.add_argument("--fresh-eval-file", default=str(FRESH_EVAL_PATH))
    ap.add_argument("--skip-sha-check", action="store_true", help="tests only: allow non-frozen benchmark files")
    ap.add_argument("--out-dir", default=None, help="default ~/.cache/comicloc/distill_r4 (dry run: .../dry_run)")
    ap.add_argument("--manifest-dir", default=None, help="default data/built-r4 (dry run: --out-dir)")
    ap.add_argument("--push-to-hub", action="store_true")
    ap.add_argument("--namespace", default=DEFAULT_NAMESPACE)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    if args.out_dir is None:
        args.out_dir = str(CACHE_ROOT / "dry_run" if args.dry_run else CACHE_ROOT)
    manifest = build(args, log=lambda msg: print(msg, file=sys.stderr, flush=True))
    print(json.dumps({k: manifest[k] for k in ("distill", "train_stats", "counts", "spend", "contamination_clean")
                      if k in manifest} | ({"hub": manifest["hub"]} if "hub" in manifest else {}), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
