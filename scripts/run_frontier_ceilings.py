"""Frontier ceiling benchmark: OpenRouter frontier models on the frozen ComicLoc multi-turn harness.

A diagnostic side-study, never the official benchmark: ``comicloc/eval/run_eval.py`` stays keyless. Two frontier
models (a Claude and a Gemini) run through the *unchanged* ``comicloc.eval.harness.run_conversations`` loop (same
system prompt, same four tools, ``max_turns=8``, seed 42, temperature 0.7, top_p 0.8, 1536 new tokens) and are scored
with the unchanged ``score_scene`` + ``aggregate_run``, on

* the 60 held-out Pepper&Carrot scenes of ``data/wc_audit_report.json`` (20 ko / 20 zh / 20 ja, sample seed 42), and
* the 25 fresh unseen scenes of ``data/built/comicloc-scenes/fresh_eval.jsonl``.

``summary`` then puts Base Qwen3-4B, the ComicLoc 4B champion, GPT-4.1 and both frontier models on exactly those 60
and 25 scenes (seed 42) in ``data/frontier_ceiling_summary.json``.

Budget: every billed call is appended to a spend ledger in the cache directory, and a call is refused before it is
sent when ``ledger total + in-flight reservations + this call's worst case`` would pass ``--cap-usd`` (default
$8.00). Every response is cached by the SHA-256 of its request payload, so a rerun replays a conversation for free
and only pays for calls it has not made yet.

Secrets: ``OPENROUTER_API_KEY`` is read from the environment or ``.env`` inside Python and never printed or written;
each output JSON is scanned for every ``.env`` value before it is saved.

    uv run --offline python scripts/run_frontier_ceilings.py --dry-run
    uv run python scripts/run_frontier_ceilings.py pilot  --models anthropic/claude-opus-5.5,google/gemini-4-hydrogen
    uv run python scripts/run_frontier_ceilings.py run    --slot claude --model anthropic/claude-opus-5.5
    uv run python scripts/run_frontier_ceilings.py run    --slot gemini --model google/gemini-4-hydrogen
    uv run --offline python scripts/run_frontier_ceilings.py summary
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from comicloc.eval import HARNESS_VERSION
from comicloc.eval.backends import OpenAICompatBackend
from comicloc.eval.harness import DEFAULT_MAX_TURNS, Conversation, resolve_contract, run_conversations
from comicloc.eval.metrics import COMPOSITE_WEIGHTS, aggregate_run, aggregate_seeds, score_scene
from comicloc.eval.run_eval import load_scene_rows, rows_digest
from comicloc.schema import ComicScene

OPENROUTER_URL = "https://openrouter.ai/api/v1"
SEED = 42
TEMPERATURE = 0.7
TOP_P = 0.8
MAX_NEW_TOKENS = 1536
LANGUAGES = ("ko", "zh", "ja")
PER_LANGUAGE = 20

HELDOUT_FILE = "data/built/comicloc-scenes/eval.jsonl"
FRESH_FILE = "data/built/comicloc-scenes/fresh_eval.jsonl"
ALIGN_FILE = "data/wc_audit_report.json"
HELDOUT_FULL_SHA = "f3249dc837614648d922eb75e5def72df311adc96e0e37821fe9135002f7c2f1"  # all 135 held-out scenes
FRESH_SHA = "53b4ab08cf529345aeadd813d06b706f074ded7a825052e202eae9f25cbf986f"
SUMMARY_FILE = "data/frontier_ceiling_summary.json"
DEFAULT_CACHE = Path.home() / ".cache" / "comicloc" / "frontier_ceilings"

DEFAULT_CLAUDE = "anthropic/claude-opus-5.5"
CLAUDE_FALLBACKS = ("anthropic/claude-sonnet-5.5", "anthropic/claude-sonnet-4")
DEFAULT_GEMINI = "google/gemini-4-hydrogen"
BALANCE_USD = 11.15
TOTAL_CAP_USD = 8.00
CLAUDE_FULL_RUN_LIMIT_USD = 5.50  # projected 85-scene cost above which the Claude slot falls back to Sonnet
N_FULL_SCENES = 85

# Output files per (slot, split). The slot keeps its file name even when the Claude slot falls back to Sonnet; the
# exact model id is recorded inside every file.
OUTPUTS = {
    ("claude", "heldout60"): "data/frontier_ref_claude_opus_60.json",
    ("claude", "fresh25"): "data/frontier_ref_claude_opus_fresh.json",
    ("gemini", "heldout60"): "data/frontier_ref_gemini4_60.json",
    ("gemini", "fresh25"): "data/frontier_ref_gemini4_fresh.json",
}
# (label, held-out report, fresh report). Seed-42 rows of each are scored on the same 60 / 25 scenes.
LEADERBOARD = (
    ("Base Qwen3-4B", "eval_results/base.json", "eval_results/fresh_base.json"),
    ("ComicLoc 4B Local Champion", "eval_results_r2/r2_wc_step40.json", "eval_results_r2/fresh_r2_wc_step40.json"),
    ("GPT-4.1", "data/frontier_ref_gpt41_eval.json", "data/frontier_ref_gpt41_fresh.json"),
    ("claude", OUTPUTS[("claude", "heldout60")], OUTPUTS[("claude", "fresh25")]),
    ("gemini", OUTPUTS[("gemini", "heldout60")], OUTPUTS[("gemini", "fresh25")]),
)
SUMMARY_METRICS = (
    "comicloc_score", "json_valid_rate", "bubble_coverage_rate", "sfx_coverage_rate", "glossary_consistency_rate",
    "zero_residual_script_rate", "bubble_fit_rate", "injection_pass_rate", "chrf_pp", "answered_rate",
    "mean_tool_calls", "tool_error_rate",
)
RETRYABLE = (408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529)
# Used only for the pre-call worst-case reservation when live pricing is unavailable (USD per token).
FALLBACK_PRICING = {
    "anthropic/claude-opus-5.5": (4e-6, 20e-6),
    "anthropic/claude-sonnet-5.5": (2e-6, 10e-6),
    "anthropic/claude-sonnet-4": (3e-6, 15e-6),
    "google/gemini-4-hydrogen": (1.5e-6, 7.5e-6),
}


# --- secrets --------------------------------------------------------------------------------------------------------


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


def assert_no_secrets(text: str, secrets: Sequence[str]) -> None:
    for value in secrets:
        if value and len(value) >= 8 and value in text:
            raise RuntimeError("refusing to write: the output contains a value from the env file")


def write_json(path: Path, data: Any, secrets: Sequence[str]) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    assert_no_secrets(text, secrets)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# --- scenes ---------------------------------------------------------------------------------------------------------


def _abs(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO / p


def load_rows(path: str | Path) -> tuple[list[dict[str, Any]], str]:
    return load_scene_rows(str(_abs(path)))


def stratified_sample(scenes: dict[str, ComicScene], per_language: int, seed: int) -> list[str]:
    """The draw of ``scripts/audit_wc_trajectories.py``: ``per_language`` ids per language with
    ``random.Random(seed)`` over sorted ids, languages in ko, zh, ja order."""
    rng = random.Random(seed)
    picked: list[str] = []
    for lang in LANGUAGES:
        pool = sorted(i for i, s in scenes.items() if s.source_lang == lang)
        picked += sorted(rng.sample(pool, per_language))
    return picked


def heldout_ids(align_file: str | Path = ALIGN_FILE) -> list[str]:
    """The 60 scene ids of the White Circle audit, in its order."""
    sample = json.loads(_abs(align_file).read_text(encoding="utf-8"))["sample"]
    ids = list(sample["scene_ids"])
    if sample.get("eval_seed") != SEED or sample.get("sample_seed") != SEED:
        raise ValueError(f"{align_file}: expected eval_seed and sample_seed {SEED}")
    if len(ids) != len(LANGUAGES) * PER_LANGUAGE or len(set(ids)) != len(ids):
        raise ValueError(f"{align_file}: expected {len(LANGUAGES) * PER_LANGUAGE} distinct scene ids")
    return ids


def heldout_rows(eval_file: str | Path = HELDOUT_FILE, align_file: str | Path = ALIGN_FILE,
                 expected_sha: str | None = HELDOUT_FULL_SHA) -> tuple[list[dict[str, Any]], str, str]:
    """``(rows of the 60 scenes in audit order, subset sha256, full-file sha256)``. Fails closed on any drift."""
    rows, full_sha = load_rows(eval_file)
    if expected_sha and full_sha != expected_sha:
        raise ValueError(f"{eval_file}: sha256 {full_sha} != frozen {expected_sha}")
    by_id = {r["scene_id"]: r for r in rows}
    ids = heldout_ids(align_file)
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f"audit scene ids missing from {eval_file}: {missing[:5]}")
    langs = [by_id[i]["source_lang"] for i in ids]
    if any(langs.count(lang) != PER_LANGUAGE for lang in LANGUAGES):
        raise ValueError("audit sample is not 20 ko / 20 zh / 20 ja")
    subset = [by_id[i] for i in ids]
    return subset, rows_digest(subset), full_sha


def fresh_rows(fresh_file: str | Path = FRESH_FILE, expected_sha: str | None = FRESH_SHA
               ) -> tuple[list[dict[str, Any]], str]:
    rows, sha = load_rows(fresh_file)
    if expected_sha and sha != expected_sha:
        raise ValueError(f"{fresh_file}: sha256 {sha} != frozen {expected_sha}")
    return rows, sha


def pilot_ids(ids: Sequence[str]) -> list[str]:
    """One scene per language: the first ko, zh and ja id of the held-out sample."""
    return [ids[k * PER_LANGUAGE] for k in range(len(LANGUAGES))]


# --- spend ledger ---------------------------------------------------------------------------------------------------


class BudgetExceeded(RuntimeError):
    pass


class HTTPStatusError(RuntimeError):
    def __init__(self, status: int, detail: str = ""):
        super().__init__(f"HTTP {status}{': ' + detail if detail else ''}")
        self.status = status


class Ledger:
    """Append-only record of every billed OpenRouter call, persisted next to the response cache so the spend cap
    holds across separate invocations (pilot, then each full run)."""

    def __init__(self, path: Path | None):
        self.path = path
        self._lock = threading.Lock()
        self.entries: list[dict[str, Any]] = []
        if path is not None and path.is_file():
            self.entries = json.loads(path.read_text(encoding="utf-8")).get("entries", [])

    def total(self, model: str | None = None) -> float:
        with self._lock:
            return sum(e["cost_usd"] for e in self.entries if model is None or e["model"] == model)

    def by_model(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        with self._lock:
            for e in self.entries:
                row = out.setdefault(e["model"], {"billed_usd": 0.0, "billed_calls": 0, "prompt_tokens": 0,
                                                  "completion_tokens": 0, "cached_prompt_tokens": 0})
                row["billed_usd"] += e["cost_usd"]
                row["billed_calls"] += 1
                row["prompt_tokens"] += e.get("prompt_tokens", 0)
                row["completion_tokens"] += e.get("completion_tokens", 0)
                row["cached_prompt_tokens"] += e.get("cached_prompt_tokens", 0)
        for row in out.values():
            row["billed_usd"] = round(row["billed_usd"], 6)
        return out

    def record(self, entry: dict[str, Any]) -> None:
        with self._lock:
            self.entries.append(entry)
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_name(f".{self.path.name}.{threading.get_ident()}.tmp")
                tmp.write_text(json.dumps({"entries": self.entries}, indent=1), encoding="utf-8")
                os.replace(tmp, self.path)


# --- OpenRouter client ----------------------------------------------------------------------------------------------


def _requests_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> tuple[int, Any]:
    import requests

    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    try:
        body = resp.json()
    except ValueError:
        body = None
    return resp.status_code, body


def _requests_get(url: str, timeout: float) -> Any:
    import requests

    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


# Module-level so tests can swap in fakes; ``--dry-run`` never reaches either.
HTTP_POST: Callable[[str, dict[str, str], dict[str, Any], float], tuple[int, Any]] = _requests_post
HTTP_GET: Callable[[str, float], Any] = _requests_get


def fetch_live_models(timeout: float = 60.0) -> dict[str, dict[str, Any]]:
    data = HTTP_GET(f"{OPENROUTER_URL}/models", timeout)
    return {m["id"]: m for m in data.get("data", [])}


def model_pricing(live: dict[str, dict[str, Any]], model: str) -> tuple[float, float]:
    """USD per prompt token and per completion token."""
    if model in live:
        p = live[model].get("pricing") or {}
        return float(p.get("prompt") or 0.0), float(p.get("completion") or 0.0)
    return FALLBACK_PRICING.get(model, (15e-6, 75e-6))


def backoff_seconds(attempt: int) -> float:
    """Exponential backoff with jitter for retry ``attempt`` (0-based): 2, 4, 8, ... capped at 60 s."""
    return min(60.0, 2.0 * (2 ** attempt)) + random.random()


class OpenRouterClient:
    """Thread-safe chat client: disk cache keyed by the payload hash, retries with exponential backoff on 429/5xx,
    and a hard spend cap checked *before* each billed call."""

    def __init__(self, api_key: str, *, ledger: Ledger, cache_dir: Path | None, cap_usd: float,
                 pricing: dict[str, tuple[float, float]], model_caps: dict[str, float] | None = None,
                 max_retries: int = 6, timeout: float = 300.0, sleep: Callable[[float], None] = time.sleep):
        self._api_key = api_key
        self.ledger = ledger
        self.cache_dir = cache_dir
        self.cap_usd = cap_usd
        self.model_caps = model_caps or {}
        self.pricing = pricing
        self.max_retries = max_retries
        self.timeout = timeout
        self._sleep = sleep
        self._lock = threading.Lock()
        self._reserved: dict[str, float] = {}
        self.stats = {"requests": 0, "billed_calls": 0, "cache_hits": 0, "retries": 0, "run_billed_usd": 0.0}

    @staticmethod
    def cache_key(payload: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def _cache_path(self, key: str) -> Path | None:
        return None if self.cache_dir is None else self.cache_dir / "calls" / key[:2] / f"{key}.json"

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        path = self._cache_path(key)
        if path is None or not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _cache_put(self, key: str, body: dict[str, Any]) -> None:
        path = self._cache_path(key)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{key}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    def worst_case_usd(self, payload: dict[str, Any]) -> float:
        """Upper bound for one call: ~2 chars per prompt token (conservative for CJK) plus a full ``max_tokens``
        completion, at full (uncached) prices."""
        pin, pout = self.pricing.get(payload["model"], FALLBACK_PRICING.get(payload["model"], (15e-6, 75e-6)))
        prompt_tokens = len(json.dumps(payload, ensure_ascii=False)) / 2
        return prompt_tokens * pin + int(payload.get("max_tokens") or MAX_NEW_TOKENS) * pout

    def _reserve(self, model: str, amount: float) -> None:
        with self._lock:
            reserved = sum(self._reserved.values())
            total = self.ledger.total() + reserved + amount
            if total > self.cap_usd:
                raise BudgetExceeded(f"spend cap ${self.cap_usd:.2f}: ledger ${self.ledger.total():.4f} + in-flight "
                                     f"${reserved:.4f} + next call worst case ${amount:.4f} would exceed it")
            cap = self.model_caps.get(model)
            if cap is not None and self.ledger.total(model) + self._reserved.get(model, 0.0) + amount > cap:
                raise BudgetExceeded(f"{model} cap ${cap:.2f} reached (ledger ${self.ledger.total(model):.4f})")
            self._reserved[model] = self._reserved.get(model, 0.0) + amount

    def _release(self, model: str, amount: float) -> None:
        with self._lock:
            self._reserved[model] = self._reserved.get(model, 0.0) - amount

    @staticmethod
    def usage_of(body: dict[str, Any]) -> dict[str, Any]:
        usage = body.get("usage") or {}
        return {
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "cached_prompt_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
            "reasoning_tokens": int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
            "cost_usd": float(usage["cost"]) if usage.get("cost") is not None else None,
        }

    def chat(self, payload: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """``(response body, from_cache)``."""
        key = self.cache_key(payload)
        cached = self._cache_get(key)
        if cached is not None:
            with self._lock:
                self.stats["cache_hits"] += 1
            return cached, True
        model = payload["model"]
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json",
                   "X-Title": "comicloc frontier ceiling (diagnostic)"}
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            worst = self.worst_case_usd(payload)
            self._reserve(model, worst)
            try:
                with self._lock:
                    self.stats["requests"] += 1
                status, body = HTTP_POST(f"{OPENROUTER_URL}/chat/completions", headers, payload, self.timeout)
                if isinstance(body, dict) and body.get("usage"):
                    # Billed even if the body is unusable below: record what OpenRouter charged.
                    usage = self.usage_of(body)
                    cost = usage["cost_usd"]
                    if cost is None:
                        pin, pout = self.pricing.get(model, (0.0, 0.0))
                        cost = usage["prompt_tokens"] * pin + usage["completion_tokens"] * pout
                    self.ledger.record({"model": model, "cost_usd": cost, "key": key,
                                        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                        **{k: v for k, v in usage.items() if k != "cost_usd"}})
                    with self._lock:
                        self.stats["billed_calls"] += 1
                        self.stats["run_billed_usd"] += cost
                if status != 200 or not isinstance(body, dict):
                    raise HTTPStatusError(status, _error_detail(body))
                if body.get("error"):
                    err = body["error"] if isinstance(body["error"], dict) else {}
                    raise HTTPStatusError(int(err.get("code") or 502), _error_detail(body))
                if not body.get("choices"):
                    raise HTTPStatusError(502, "no choices in response")
                self._cache_put(key, body)
                return body, False
            except HTTPStatusError as exc:
                last = exc
                if exc.status not in RETRYABLE:
                    raise
            except BudgetExceeded:
                raise
            except Exception as exc:  # noqa: BLE001 - connection errors and timeouts are retried
                last = RuntimeError(f"{type(exc).__name__}")
            finally:
                self._release(model, worst)
            if attempt < self.max_retries:
                with self._lock:
                    self.stats["retries"] += 1
                self._sleep(backoff_seconds(attempt))
        assert last is not None
        raise last


def _error_detail(body: Any) -> str:
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        return str(body["error"].get("message") or "")[:200]
    return ""


# --- harness backend ------------------------------------------------------------------------------------------------


def reply_text(message: dict[str, Any]) -> str:
    """The assistant reply as harness text, exactly as ``OpenAICompatBackend._one`` builds it: content, then each
    native tool call as a ``<tool_call>`` block."""
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    text = str(content)
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = fn.get("arguments")
        text += "\n<tool_call>\n" + json.dumps({"name": fn.get("name"), "arguments": args}, ensure_ascii=False) + \
                "\n</tool_call>"
    return text


class OpenRouterBackend:
    """``comicloc.eval.harness.Backend`` over OpenRouter. The wire messages are ``OpenAICompatBackend._wire`` of the
    harness messages; two transport-only additions never change the text the model sees:

    * ``prompt_caching`` (Anthropic): ``cache_control`` on the system and the newest message so later turns read the
      shared prefix from Anthropic's prompt cache;
    * ``reasoning_details`` returned by a reasoning model are passed back on its own assistant turns, as OpenRouter
      requires for multi-turn tool use with reasoning models.
    """

    def __init__(self, model: str, client: OpenRouterClient, *, concurrency: int = 3,
                 reasoning: dict[str, Any] | None = None, prompt_caching: bool | None = None):
        self.model = model
        self.client = client
        self.concurrency = concurrency
        self.reasoning = reasoning
        self.prompt_caching = model.startswith("anthropic/") if prompt_caching is None else prompt_caching
        self.name = f"openrouter:{model}"
        self.keyless = False
        self.temperature, self.top_p, self.max_new_tokens = TEMPERATURE, TOP_P, MAX_NEW_TOKENS

    def wire(self, conv: Conversation) -> list[dict[str, Any]]:
        messages = OpenAICompatBackend._wire(conv.messages)
        details = conv.meta.get("reasoning_details") or {}
        k = 0
        for m in messages:
            if m["role"] == "assistant":
                if details.get(k):
                    m["reasoning_details"] = details[k]
                k += 1
        if self.prompt_caching:
            for idx in {0, len(messages) - 1}:
                m = messages[idx]
                if isinstance(m.get("content"), str) and m["content"]:
                    m["content"] = [{"type": "text", "text": m["content"], "cache_control": {"type": "ephemeral"}}]
        return messages

    def payload(self, conv: Conversation, seed: int) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": self.wire(conv),
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_new_tokens,
            "seed": seed,
            "usage": {"include": True},
        }
        if conv.tools:
            body["tools"] = conv.tools
        if self.reasoning is not None:
            body["reasoning"] = self.reasoning
        return body

    def _one(self, conv: Conversation, seed: int) -> str:
        body, from_cache = self.client.chat(self.payload(conv, seed))
        choice = body["choices"][0]
        message = choice.get("message") or {}
        n_assistant = sum(1 for m in conv.messages if m["role"] == "assistant")
        if message.get("reasoning_details"):
            conv.meta.setdefault("reasoning_details", {})[n_assistant] = message["reasoning_details"]
        usage = OpenRouterClient.usage_of(body)
        conv.meta.setdefault("calls", []).append({
            "turn": n_assistant, "cache_hit": from_cache, "returned_model": body.get("model"),
            "provider": body.get("provider"), "finish_reason": choice.get("finish_reason"), **usage,
        })
        return reply_text(message)

    def generate(self, convs: list[Conversation], seed: int) -> list[str]:
        with ThreadPoolExecutor(max_workers=max(1, self.concurrency)) as pool:
            return list(pool.map(lambda c: self._one(c, seed), convs))


# --- evaluation -----------------------------------------------------------------------------------------------------


def run_metrics(convs: Sequence[Conversation]) -> tuple[dict[str, Any], list[Any]]:
    """Exactly ``comicloc.eval.run_eval.evaluate``'s per-seed block."""
    scores = [score_scene(c.scene, c.final_text, trajectory=c.messages) for c in convs]
    metrics = aggregate_run(scores)
    metrics["mean_tool_calls"] = sum(c.tool_calls for c in convs) / max(1, len(convs))
    metrics["tool_error_rate"] = sum(c.tool_errors for c in convs) / max(1, sum(c.tool_calls for c in convs))
    metrics["answered_rate"] = sum(c.final_text is not None for c in convs) / max(1, len(convs))
    return metrics, scores


def conversation_cost(conv: Conversation) -> dict[str, Any]:
    calls = conv.meta.get("calls") or []
    return {
        "calls": len(calls),
        "cost_usd": round(sum(c["cost_usd"] or 0.0 for c in calls), 6),
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "completion_tokens": sum(c["completion_tokens"] for c in calls),
        "cached_prompt_tokens": sum(c["cached_prompt_tokens"] for c in calls),
        "reasoning_tokens": sum(c["reasoning_tokens"] for c in calls),
        "truncated_replies": sum(c["finish_reason"] == "length" for c in calls),
    }


def save_conversations(cache_dir: Path | None, model: str, convs: Sequence[Conversation]) -> None:
    if cache_dir is None:
        return
    folder = cache_dir / "conversations" / model.replace("/", "__")
    folder.mkdir(parents=True, exist_ok=True)
    for c in convs:
        record = {"model": model, "scene_id": c.scene.scene_id, "seed": SEED, "turns": c.turns,
                  "tool_calls": c.tool_calls, "tool_errors": c.tool_errors, "final_text": c.final_text,
                  "messages": c.messages, "calls": c.meta.get("calls", []), "cost": conversation_cost(c)}
        (folder / f"{c.scene.scene_id}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")


def evaluate_split(backend: OpenRouterBackend, rows: Sequence[dict[str, Any]], *, split: str, eval_file: str,
                   eval_sha: str, source_sha: str, live_model: dict[str, Any] | None,
                   cache_dir: Path | None) -> dict[str, Any]:
    scenes = [ComicScene.from_dict(r) for r in rows]
    contract = resolve_contract("auto")
    t0 = time.time()
    convs = run_conversations(backend, scenes, SEED, max_turns=DEFAULT_MAX_TURNS, contract=contract)
    metrics, scores = run_metrics(convs)
    metrics["wall_seconds"] = round(time.time() - t0, 3)
    save_conversations(cache_dir, backend.model, convs)
    costs = [conversation_cost(c) for c in convs]
    returned = sorted({str(call.get("returned_model")) for c in convs for call in c.meta.get("calls", [])})
    providers = sorted({str(call.get("provider")) for c in convs for call in c.meta.get("calls", [])})
    supported = set((live_model or {}).get("supported_parameters") or [])
    return {
        "harness_version": HARNESS_VERSION,
        "model": backend.model,
        "backend": "openrouter",
        "backend_name": backend.name,
        "split": split,
        "eval_file": eval_file,
        "eval_sha256": eval_sha,
        "source_eval_sha256": source_sha,
        "scene_ids": [s.scene_id for s in scenes],
        "n_scenes": len(scenes),
        "seeds": [SEED],
        "keyless": False,
        "diagnostic_only": True,
        "note": "Diagnostic frontier ceiling via OpenRouter on the frozen multi-turn harness; not the official "
                "keyless eval.",
        "composite_weights": COMPOSITE_WEIGHTS,
        "generation": {"temperature": TEMPERATURE, "top_p": TOP_P, "max_new_tokens": MAX_NEW_TOKENS,
                       "max_turns": DEFAULT_MAX_TURNS},
        "harness_contract": contract.label,
        "openrouter": {
            "requested_model": backend.model,
            "returned_models": returned,
            "providers": providers,
            "reasoning": backend.reasoning,
            "prompt_caching": backend.prompt_caching,
            "sampling_params_not_supported_by_model": sorted(
                p for p in ("temperature", "top_p", "seed") if live_model is not None and p not in supported),
            "pricing_usd_per_mtok": None if live_model is None else {
                k: round(float((live_model.get("pricing") or {}).get(k) or 0) * 1e6, 4)
                for k in ("prompt", "completion")},
            "usd": round(sum(c["cost_usd"] for c in costs), 6),
            "calls": sum(c["calls"] for c in costs),
            "prompt_tokens": sum(c["prompt_tokens"] for c in costs),
            "completion_tokens": sum(c["completion_tokens"] for c in costs),
            "cached_prompt_tokens": sum(c["cached_prompt_tokens"] for c in costs),
            "reasoning_tokens": sum(c["reasoning_tokens"] for c in costs),
            "truncated_replies": sum(c["truncated_replies"] for c in costs),
        },
        "per_seed": {str(SEED): metrics},
        "aggregate": aggregate_seeds([metrics]),
        "primary_metric": "comicloc_score",
        "primary_mean": metrics["comicloc_score"],
        "primary_std": 0.0,
        "samples": {str(SEED): [
            {"scene_id": c.scene.scene_id, "final_text": c.final_text, "turns": c.turns, "tool_calls": c.tool_calls,
             "tool_errors": c.tool_errors, "cost_usd": cost["cost_usd"], "score": s.to_dict()}
            for c, s, cost in zip(convs, scores, costs)
        ]},
    }


# --- model choice ---------------------------------------------------------------------------------------------------


def scene_items(row: dict[str, Any]) -> int:
    return len(row.get("bubbles") or []) + len(row.get("sfx") or [])


def project_full_run(pilot_cost_usd: float, pilot_rows: Sequence[dict[str, Any]],
                     full_rows: Sequence[dict[str, Any]]) -> float:
    """Pilot cost scaled by bubble+SFX item count. Tool calls (one ``check_bubble_fit`` per item) and the turns that
    re-send the growing context both scale with items, and the 3 pilot scenes are smaller than the average held-out
    scene, so a per-scene average would under-project."""
    return pilot_cost_usd / max(1, sum(map(scene_items, pilot_rows))) * sum(map(scene_items, full_rows))


def choose_claude_model(projections: dict[str, float], *, gemini_projection: float = 0.0,
                        cap_left: float = TOTAL_CAP_USD, limit: float = CLAUDE_FULL_RUN_LIMIT_USD) -> str | None:
    """The first Claude model (Opus, then the fallbacks) whose projected 85-scene cost stays within ``limit`` and,
    together with the Gemini run, within the cap still left. ``None`` when no piloted Claude model fits."""
    for model in (DEFAULT_CLAUDE, *CLAUDE_FALLBACKS):
        proj = projections.get(model)
        if proj is not None and proj <= limit and proj + gemini_projection <= cap_left:
            return model
    return None


# --- leaderboard ----------------------------------------------------------------------------------------------------


def _rescore_samples(samples: Sequence[dict[str, Any]], scenes: dict[str, ComicScene], ids: Sequence[str]
                     ) -> tuple[dict[str, Any], dict[str, Any]]:
    """Seed-42 metrics on ``ids`` from a report's saved final answers, with the frozen ``score_scene`` and
    ``aggregate_run``. Saved samples carry no trajectory (only injection scenes need it; the held-out set has none)
    and older reports carry no per-scene tool error count, so ``tool_error_rate`` is ``None`` for them."""
    by_id = {s["scene_id"]: s for s in samples}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f"report lacks seed-{SEED} samples for {missing[:5]}")
    picked = [by_id[i] for i in ids]
    scores = [score_scene(scenes[i], by_id[i].get("final_text")) for i in ids]
    metrics = aggregate_run(scores)
    metrics["mean_tool_calls"] = sum(s.get("tool_calls", 0) for s in picked) / len(picked)
    metrics["answered_rate"] = sum(s.get("final_text") is not None for s in picked) / len(picked)
    if all("tool_errors" in s for s in picked):
        metrics["tool_error_rate"] = sum(s["tool_errors"] for s in picked) / max(1, sum(s["tool_calls"] for s in picked))
    else:
        metrics["tool_error_rate"] = None
    agree = all(
        new.to_dict()[k] == old["score"][k]
        for new, old in zip(scores, picked) if "score" in old
        for k in ("json_valid", "bubble_coverage", "sfx_coverage", "glossary_consistency", "zero_residual",
                  "bubble_fit")
    )
    return metrics, {"rescored_from_saved_answers": True, "matches_saved_scene_scores": agree}


def split_metrics(report: dict[str, Any], scenes: dict[str, ComicScene], ids: Sequence[str], subset_sha: str,
                  source_sha: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Seed-42 metrics of ``report`` on exactly ``ids``. A report run on exactly that set (same subset sha) is used
    as-is; a report run on the full source file is re-scored on the subset from its saved answers."""
    if SEED not in report.get("seeds", []) and str(SEED) not in report.get("per_seed", {}):
        raise ValueError(f"report {report.get('model')} has no seed {SEED}")
    if report.get("eval_sha256") == subset_sha:
        provenance = {"rescored_from_saved_answers": False, "source": "per_seed"}
        return dict(report["per_seed"][str(SEED)]), provenance
    if report.get("eval_sha256") != source_sha:
        raise ValueError(f"report {report.get('model')} eval_sha256 {report.get('eval_sha256')} matches neither "
                         f"{subset_sha} nor {source_sha}")
    if len(ids) == report.get("n_scenes"):  # the full source file is the comparison set
        metrics = dict(report["per_seed"][str(SEED)])
        _, check = _rescore_samples(report["samples"][str(SEED)], scenes, ids)
        return metrics, {"rescored_from_saved_answers": False, "source": "per_seed",
                         "matches_saved_scene_scores": check["matches_saved_scene_scores"]}
    return _rescore_samples(report["samples"][str(SEED)], scenes, ids)


def _pick(metrics: dict[str, Any]) -> dict[str, Any]:
    return {k: metrics.get(k) for k in SUMMARY_METRICS}


def build_summary(*, ledger: Ledger, labels: dict[str, str], heldout: tuple[list[dict[str, Any]], str, str],
                  fresh: tuple[list[dict[str, Any]], str], leaderboard: Sequence[tuple[str, str, str]] = LEADERBOARD,
                  ) -> dict[str, Any]:
    h_rows, h_sha, h_full = heldout
    f_rows, f_sha = fresh
    h_scenes = {r["scene_id"]: ComicScene.from_dict(r) for r in h_rows}
    f_scenes = {r["scene_id"]: ComicScene.from_dict(r) for r in f_rows}
    h_ids, f_ids = [r["scene_id"] for r in h_rows], [r["scene_id"] for r in f_rows]
    spend = ledger.by_model()
    entries: list[dict[str, Any]] = []
    for slot, h_path, f_path in leaderboard:
        h_rep = json.loads(_abs(h_path).read_text(encoding="utf-8"))
        f_rep = json.loads(_abs(f_path).read_text(encoding="utf-8"))
        h_metrics, h_prov = split_metrics(h_rep, h_scenes, h_ids, h_sha, h_full)
        f_metrics, f_prov = split_metrics(f_rep, f_scenes, f_ids, f_sha, f_sha)
        model = str(h_rep.get("model"))
        if str(f_rep.get("model")) != model:
            raise ValueError(f"{slot}: held-out model {model} != fresh model {f_rep.get('model')}")
        via_openrouter = h_rep.get("backend") == "openrouter"
        entry = {
            "label": labels.get(slot, slot),
            "model": model,
            "backend": h_rep.get("backend"),
            "via_openrouter": via_openrouter,
            "keyless": bool(h_rep.get("keyless")),
            "diagnostic_only": not bool(h_rep.get("keyless")),
            "reports": {"heldout60": h_path, "fresh25": f_path},
            "report_eval_sha256": {"heldout60": h_rep.get("eval_sha256"), "fresh25": f_rep.get("eval_sha256")},
            "heldout60": {**_pick(h_metrics), "provenance": h_prov},
            "fresh25": {**_pick(f_metrics), "provenance": f_prov},
        }
        if via_openrouter:
            run_usd = {"heldout60": h_rep["openrouter"]["usd"], "fresh25": f_rep["openrouter"]["usd"]}
            entry["openrouter"] = {
                "model_id": model,
                "returned_models": sorted(set(h_rep["openrouter"]["returned_models"])
                                          | set(f_rep["openrouter"]["returned_models"])),
                "providers": sorted(set(h_rep["openrouter"]["providers"]) | set(f_rep["openrouter"]["providers"])),
                "reasoning": h_rep["openrouter"].get("reasoning"),
                "prompt_caching": h_rep["openrouter"].get("prompt_caching"),
                "sampling_params_not_supported_by_model":
                    h_rep["openrouter"].get("sampling_params_not_supported_by_model"),
                "run_usd": run_usd,
                "run_usd_total": round(sum(run_usd.values()), 6),
                "billed_usd_total": spend.get(model, {}).get("billed_usd", 0.0),
                "billed_calls": spend.get(model, {}).get("billed_calls", 0),
            }
        else:
            entry["openrouter"] = None
        entries.append(entry)

    def board(split: str) -> list[dict[str, Any]]:
        ranked = sorted(entries, key=lambda e: e[split]["comicloc_score"], reverse=True)
        return [{"rank": k + 1, "label": e["label"], "model": e["model"],
                 "comicloc_score": round(e[split]["comicloc_score"], 4)} for k, e in enumerate(ranked)]

    billed_total = round(ledger.total(), 6)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": "Apples-to-apples frontier ceiling: five models on the exact same 60 held-out Pepper&Carrot scenes "
                   "and 25 fresh unseen scenes, seed 42, frozen multi-turn harness and metric suite.",
        "diagnostic_only": True,
        "keyless": False,
        "protocol": {
            "harness": "comicloc.eval.harness.run_conversations", "scoring": "comicloc.eval.metrics.score_scene + "
            "aggregate_run", "harness_version": HARNESS_VERSION, "max_turns": DEFAULT_MAX_TURNS, "seed": SEED,
            "temperature": TEMPERATURE, "top_p": TOP_P, "max_new_tokens": MAX_NEW_TOKENS,
            "composite_weights": COMPOSITE_WEIGHTS,
        },
        "splits": {
            "heldout60": {"eval_file": HELDOUT_FILE, "align_file": ALIGN_FILE, "source_eval_sha256": h_full,
                          "eval_sha256": h_sha, "n_scenes": len(h_ids),
                          "languages": {lang: sum(s.source_lang == lang for s in h_scenes.values())
                                        for lang in LANGUAGES},
                          "scene_ids": h_ids},
            "fresh25": {"eval_file": FRESH_FILE, "eval_sha256": f_sha, "n_scenes": len(f_ids), "scene_ids": f_ids},
        },
        "leaderboard": {"heldout60": board("heldout60"), "fresh25": board("fresh25")},
        "models": entries,
        "openrouter_spend": {
            "balance_before_usd": BALANCE_USD, "cap_usd": TOTAL_CAP_USD, "billed_usd_total": billed_total,
            "by_model": spend, "note": "billed_usd counts every billed call (pilot, retries, both splits) from the "
            "spend ledger; run_usd attributes each final conversation's calls to its split.",
        },
        "notes": [
            ("Base, Champion and GPT-4.1 held-out numbers are re-scored on the 60-scene subset from their saved "
             "seed-42 answers with the frozen score_scene/aggregate_run; their tool_error_rate is null on that subset "
             "because the saved samples carry no per-scene tool error count."),
            "injection_pass_rate is null on heldout60: the held-out Pepper&Carrot set has no injection scenes.",
            ("GPT-4.1 was run earlier through the OpenAI API (openai_compat backend), not OpenRouter; its spend is "
             "not part of this ledger."),
        ],
    }


# --- CLI ------------------------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="run_frontier_ceilings.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", nargs="?", default="plan", choices=["plan", "pilot", "run", "summary"])
    p.add_argument("--dry-run", action="store_true", help="validate scenes, shas and budget; no network, no key")
    p.add_argument("--models", default=f"{DEFAULT_CLAUDE},{DEFAULT_GEMINI}", help="pilot: comma-separated model ids")
    p.add_argument("--slot", choices=["claude", "gemini"], help="run: which output files to write")
    p.add_argument("--model", help="run: OpenRouter model id")
    p.add_argument("--splits", default="heldout60,fresh25")
    p.add_argument("--reasoning", default=None,
                   help='JSON for the OpenRouter "reasoning" field, e.g. \'{"enabled": false}\' (default: omitted)')
    p.add_argument("--cap-usd", type=float, default=TOTAL_CAP_USD, help="hard spend cap across all live calls")
    p.add_argument("--model-cap-usd", type=float, default=None, help="run: extra cap for this model's ledger total")
    p.add_argument("--concurrency", type=int, default=3)
    p.add_argument("--max-retries", type=int, default=6)
    p.add_argument("--env-file", default=".env")
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    p.add_argument("--claude-label", default=None, help="summary: leaderboard label for the Claude slot")
    p.add_argument("--gemini-label", default=None, help="summary: leaderboard label for the Gemini slot")
    p.add_argument("--out", default=SUMMARY_FILE, help="summary output")
    return p


def _plan(args: argparse.Namespace, ledger: Ledger) -> int:
    h_rows, h_sha, h_full = heldout_rows()
    f_rows, f_sha = fresh_rows()
    recomputed = stratified_sample({r["scene_id"]: ComicScene.from_dict(r) for r in load_rows(HELDOUT_FILE)[0]},
                                   PER_LANGUAGE, SEED)
    print(f"held-out: {len(h_rows)} scenes from {HELDOUT_FILE} (sha {h_full[:12]}), subset sha {h_sha[:12]}, "
          f"matches audit draw: {recomputed == [r['scene_id'] for r in h_rows]}")
    print(f"fresh:    {len(f_rows)} scenes from {FRESH_FILE} (sha {f_sha[:12]})")
    print(f"pilot:    {pilot_ids([r['scene_id'] for r in h_rows])}")
    print(f"budget:   cap ${args.cap_usd:.2f}, ledger ${ledger.total():.4f} spent, "
          f"${args.cap_usd - ledger.total():.4f} left")
    for model in args.models.split(","):
        pin, pout = FALLBACK_PRICING.get(model, (0, 0))
        print(f"model:    {model} (assumed ${pin * 1e6:.2f}/${pout * 1e6:.2f} per Mtok; live price checked on pilot)")
    print("dry run: no network call made, no key read" if args.dry_run else "")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cache_dir = Path(args.cache_dir).expanduser() if args.cache_dir else None
    ledger = Ledger(cache_dir / "ledger.json" if cache_dir else None)
    if args.dry_run or args.command == "plan":
        return _plan(args, ledger)

    env_file = read_env_file(_abs(args.env_file))
    secrets = [v for v in env_file.values() if v]
    if args.command == "summary":
        labels = {"claude": args.claude_label or "", "gemini": args.gemini_label or ""}
        for slot in ("claude", "gemini"):
            if not labels[slot]:
                labels[slot] = json.loads(_abs(OUTPUTS[(slot, "heldout60")]).read_text(encoding="utf-8"))["model"]
        summary = build_summary(ledger=ledger, labels=labels, heldout=heldout_rows(), fresh=fresh_rows())
        write_json(_abs(args.out), summary, secrets)
        for split in ("heldout60", "fresh25"):
            print(f"\n{split}")
            for row in summary["leaderboard"][split]:
                print(f"  {row['rank']}. {row['label']:<30s} {row['comicloc_score']:.4f}")
        print(f"\nOpenRouter billed total: ${summary['openrouter_spend']['billed_usd_total']:.4f}")
        return 0

    api_key = (os.environ.get("OPENROUTER_API_KEY") or env_file.get("OPENROUTER_API_KEY") or "").strip()
    if not api_key:
        print(f"missing OPENROUTER_API_KEY (environment or {args.env_file})", file=sys.stderr)
        return 2
    secrets.append(api_key)
    live = fetch_live_models()
    models = args.models.split(",") if args.command == "pilot" else [args.model]
    for model in models:
        if model not in live:
            print(f"model {model} is not in the live OpenRouter catalog", file=sys.stderr)
            return 2
    pricing = {m: model_pricing(live, m) for m in models}
    reasoning = json.loads(args.reasoning) if args.reasoning else None
    model_caps = {args.model: args.model_cap_usd} if args.command == "run" and args.model_cap_usd else {}
    client = OpenRouterClient(api_key, ledger=ledger, cache_dir=cache_dir, cap_usd=args.cap_usd, pricing=pricing,
                              model_caps=model_caps, max_retries=args.max_retries)
    h_rows, h_sha, h_full = heldout_rows()

    if args.command == "pilot":
        ids = set(pilot_ids([r["scene_id"] for r in h_rows]))
        rows = [r for r in h_rows if r["scene_id"] in ids]
        full_rows = [*h_rows, *fresh_rows()[0]]
        pilot_path = cache_dir / "pilot.json" if cache_dir else None
        out: dict[str, Any] = {"scene_ids": sorted(ids), "models": {}}
        if pilot_path is not None and pilot_path.is_file():
            out["models"] = json.loads(pilot_path.read_text(encoding="utf-8")).get("models", {})
        for model in models:
            backend = OpenRouterBackend(model, client, concurrency=args.concurrency, reasoning=reasoning)
            try:
                rep = evaluate_split(backend, rows, split="pilot3", eval_file=HELDOUT_FILE,
                                     eval_sha=rows_digest(rows), source_sha=h_full, live_model=live[model],
                                     cache_dir=cache_dir)
            except Exception as exc:  # noqa: BLE001 - report and keep piloting the other model
                print(f"{model}: pilot failed: {str(exc)[:300]}", file=sys.stderr)
                out["models"][model] = {"error": str(exc)[:300]}
                continue
            o = rep["openrouter"]
            proj = project_full_run(o["usd"], rows, full_rows)
            out["models"][model] = {"usd": o["usd"], "projected_85_usd": round(proj, 4),
                                    "naive_per_scene_projection_usd": round(o["usd"] / len(rows) * N_FULL_SCENES, 4),
                                    "reasoning_config": reasoning, "calls": o["calls"],
                                    "prompt_tokens": o["prompt_tokens"], "completion_tokens": o["completion_tokens"],
                                    "cached_prompt_tokens": o["cached_prompt_tokens"],
                                    "reasoning_tokens": o["reasoning_tokens"], "truncated": o["truncated_replies"],
                                    "returned_models": o["returned_models"], "providers": o["providers"],
                                    "unsupported_sampling": o["sampling_params_not_supported_by_model"],
                                    "comicloc_score": round(rep["primary_mean"], 4),
                                    "answered_rate": rep["per_seed"][str(SEED)]["answered_rate"],
                                    "mean_tool_calls": rep["per_seed"][str(SEED)]["mean_tool_calls"]}
            print(f"{model}: pilot ${o['usd']:.4f} for {len(rows)} scenes -> projected ${proj:.2f} for "
                  f"{N_FULL_SCENES}; score {rep['primary_mean']:.4f}; cached prompt tokens "
                  f"{o['cached_prompt_tokens']}/{o['prompt_tokens']}; reasoning tokens {o['reasoning_tokens']}")
        projections = {m: v["projected_85_usd"] for m, v in out["models"].items() if "projected_85_usd" in v}
        # Pilot calls are cached and replayed by the full run, so they count once: what is left of the cap is the
        # cap minus spend that is not a pilot of a model still in the running.
        reusable = sum(v.get("usd", 0.0) for v in out["models"].values())
        cap_left = args.cap_usd - (ledger.total() - reusable)
        out["claude_choice"] = choose_claude_model(projections, gemini_projection=projections.get(DEFAULT_GEMINI, 0.0),
                                                   cap_left=cap_left)
        out["ledger_total_usd"] = round(ledger.total(), 6)
        if pilot_path is not None:
            write_json(pilot_path, out, secrets)
        print(f"claude choice: {out['claude_choice']}; ledger total ${ledger.total():.4f} of cap ${args.cap_usd:.2f}")
        return 0

    if not args.slot or not args.model:
        print("run needs --slot and --model", file=sys.stderr)
        return 2
    backend = OpenRouterBackend(args.model, client, concurrency=args.concurrency, reasoning=reasoning)
    for split in args.splits.split(","):
        if split == "heldout60":
            rows, eval_file, eval_sha, source_sha = h_rows, HELDOUT_FILE, h_sha, h_full
        else:
            rows, eval_sha = fresh_rows()
            eval_file, source_sha = FRESH_FILE, eval_sha
        print(f"[{args.model}] {split}: {len(rows)} scenes, ledger ${ledger.total():.4f} of cap ${args.cap_usd:.2f}",
              flush=True)
        try:
            rep = evaluate_split(backend, rows, split=split, eval_file=eval_file, eval_sha=eval_sha,
                                 source_sha=source_sha, live_model=live[args.model], cache_dir=cache_dir)
        except BudgetExceeded as exc:
            print(f"[{args.model}] {split}: stopped by the budget guard: {exc}", file=sys.stderr)
            print(f"ledger total ${ledger.total():.4f}; finished calls are cached, rerun resumes for free",
                  file=sys.stderr)
            return 3
        write_json(_abs(OUTPUTS[(args.slot, split)]), rep, secrets)
        print(f"[{args.model}] {split}: comicloc_score {rep['primary_mean']:.4f}, run ${rep['openrouter']['usd']:.4f}, "
              f"this process billed ${client.stats['run_billed_usd']:.4f}, ledger ${ledger.total():.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
