"""Blind multi-family OpenRouter localization jury: pairwise A/B judging of saved held-out eval answers.

A diagnostic side-study next to the official benchmark, never part of it: ``comicloc/eval/run_eval.py`` stays
keyless and the frozen eval files are only read. This script takes the per-scene final answers already saved in two
eval reports (``samples[<seed>][*].final_text``), draws the same stratified held-out Pepper&Carrot sample as
``scripts/audit_wc_trajectories.py`` (20 ko / 20 zh / 20 ja, ``--sample-seed 42``), and asks judges from three model
families which of the two English localizations is better.

Blinding: the judge prompt holds the source scene and two anonymous candidates, never a model name, checkpoint,
report path or round label. A seeded coin flip per ``(scene_id, judge_model)`` decides whether report A is shown as
Candidate 1 or Candidate 2; verdicts are mapped back to A/B before any statistic is computed. Every prompt is checked
for leaked identifiers before it is sent.

Empty answers: a candidate with no final answer is still sent, shown as an empty answer, so every scene gets a
verdict. Each scene records ``empty_auto_loss`` (the side that would lose by rule) and the summary reports both the
all-scene rates and the rates over scenes where both answers are valid final JSON.

Statistics: per-judge and majority-vote win/tie/loss for A, per source language, mean 1-5 criterion scores per side,
position-bias diagnostics, pairwise judge agreement and Fleiss' kappa over {A wins, tie, B wins}.

Secrets: ``OPENROUTER_API_KEY`` is read from the process environment or ``--env-file`` inside Python and never
printed or written; the report is scanned for every ``--env-file`` value before it is saved. Responses are cached in
``~/.cache/comicloc/openrouter_jury/`` (outside the repo), so a rerun only pays for new prompts.

    uv run --offline python scripts/openrouter_blind_judge.py --dry-run
    uv run python scripts/openrouter_blind_judge.py                               # live, the two default R2 pairs
    uv run python scripts/openrouter_blind_judge.py \\
        --pair "R2_WC=eval_results_r2/r2_wc_step40.json::R3=eval_results_r3/r3_champion.json" \\
        --out data/openrouter_jury_r3.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from comicloc.schema import ComicScene, LocalizationOutput

OPENROUTER_URL = "https://openrouter.ai/api/v1"
DEFAULT_JUDGES = (
    "anthropic/claude-opus-5.5",
    "google/gemini-4-hydrogen",
    "openai/gpt-6.2-sol",
)
DEFAULT_PAIRS = (
    "Base=eval_results/base.json::R2_WC=eval_results_r2/r2_wc_step40.json",
    "R2_Det=eval_results_r2/r2_det_step40.json::R2_WC=eval_results_r2/r2_wc_step40.json",
)
DEFAULT_SCENES = "data/built/comicloc-scenes/eval.jsonl"
DEFAULT_ALIGN = "data/wc_audit_report.json"
DEFAULT_OUT = "data/openrouter_jury_r2.json"
DEFAULT_CACHE = Path.home() / ".cache" / "comicloc" / "openrouter_jury"
LANGUAGES = ("ko", "zh", "ja")
CRITERIA = ("natural_dialogue", "register_and_tone", "sfx_and_lettering", "bubble_conciseness")
WINNERS = ("candidate_1", "candidate_2", "tie")
VERDICTS = ("a", "tie", "b")
RETRYABLE = (408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529)
HARD_COST_CEILING_USD = 6.0
RAW_OUTPUT_LIMIT = 4000
# Family and pipeline words that would identify a candidate's origin if they appeared in its text.
FAMILY_TERMS = re.compile(r"(?i)\b(qwen\w*|grpo|sft|comicloc[\w-]*|white\s?circle|halo|checkpoint|merged|step\s?\d+)\b")

JUDGE_SYSTEM = """You are a senior comic localization editor. You compare two anonymous English localizations of the \
same comic page, translated from Korean, Chinese or Japanese, and decide which one a reader would rather see lettered \
into the speech bubbles.

Score each candidate from 1 (poor) to 5 (excellent) on four criteria:
- natural_dialogue: reads as idiomatic, fluent comic English a native speaker would say; not translationese; meaning \
of the source line kept.
- register_and_tone: each character's voice, politeness level, emotion and the scene's mood carry over; locked \
glossary names and terms are used.
- sfx_and_lettering: sound effects become punchy English SFX; no source-script characters, markup, tool calls or \
stray formatting remain; every line is present exactly once. If the page has no SFX, judge lettering cleanliness only.
- bubble_conciseness: each line is short enough for its bubble (character count against the bubble budget) without \
losing meaning.

A candidate that is empty, missing lines, or not a usable localization scores 1 on the criteria it fails. Judge only \
the text you see; the candidates are anonymous and their order is random, so do not favour either position or length \
by itself. Pick a single winner, or "tie" only when neither is meaningfully better.

Reply with one JSON object and nothing else:
{"candidate_1": {"natural_dialogue": 1-5, "register_and_tone": 1-5, "sfx_and_lettering": 1-5, \
"bubble_conciseness": 1-5}, "candidate_2": {...same keys...}, "winner": "candidate_1" | "candidate_2" | "tie", \
"justification": "one sentence"}"""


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


@dataclass(frozen=True)
class Report:
    label: str
    path: str
    model: str
    answers: dict[str, str]


def load_report(label: str, path: str, eval_seed: int) -> Report:
    full = Path(path) if Path(path).is_absolute() else REPO / path
    data = json.loads(full.read_text(encoding="utf-8"))
    samples = data["samples"][str(eval_seed)]
    return Report(label, path, str(data.get("model", "")),
                  {s["scene_id"]: str(s.get("final_text") or "") for s in samples})


def stratified_sample(scenes: dict[str, ComicScene], candidate_ids: set[str], per_language: int,
                      seed: int) -> list[str]:
    """Same draw as ``audit_wc_trajectories.stratified_sample``: ``per_language`` ids per source language with
    ``random.Random(seed)`` over sorted ids, languages in ko, zh, ja order."""
    rng = random.Random(seed)
    picked: list[str] = []
    for lang in LANGUAGES:
        pool = sorted(i for i in candidate_ids if scenes[i].source_lang == lang)
        if len(pool) < per_language:
            raise ValueError(f"only {len(pool)} {lang} scenes are in every report, need {per_language}")
        picked += sorted(rng.sample(pool, per_language))
    return picked


def parse_pair(value: str) -> tuple[tuple[str, str], tuple[str, str]]:
    if "::" not in value:
        raise ValueError(f"--pair takes A_LABEL=PATH::B_LABEL=PATH, got {value!r}")
    return tuple(parse_labeled(side) for side in value.split("::", 1))  # type: ignore[return-value]


def parse_labeled(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise ValueError(f"expected LABEL=PATH, got {value!r}")
    label, path = value.split("=", 1)
    if not label.strip() or not path.strip():
        raise ValueError(f"expected LABEL=PATH, got {value!r}")
    return label.strip(), path.strip()


# --- candidates and the blind prompt --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    """One report's answer for one scene, as the judge will see it."""

    status: str  # valid | recovered | unparseable | empty
    items: dict[str, str] = field(default_factory=dict)
    raw: str = ""

    @property
    def valid(self) -> bool:
        return self.status == "valid"

    @property
    def empty(self) -> bool:
        return self.status == "empty"


def make_candidate(final_text: str) -> Candidate:
    text = final_text.strip()
    if not text:
        return Candidate("empty")
    out, _ = LocalizationOutput.parse(text, strict=True)
    status = "valid"
    if out is None:
        out, _ = LocalizationOutput.parse(text, strict=False)
        status = "recovered"
    if out is None:
        return Candidate("unparseable", raw=text)
    items = {t.id: t.text_en for t in out.translations}
    items.update({s.id: s.text_en for s in out.sfx_translations})
    return Candidate(status, items)


def forbidden_terms(reports: Sequence[Report]) -> list[str]:
    """Every string that identifies a candidate's origin: labels, model ids and their basenames, report paths and
    their stems."""
    terms: set[str] = set()
    for r in reports:
        terms.add(r.label)
        terms.add(r.path)
        terms.add(Path(r.path).stem)
        terms.add(Path(r.path).name)
        if r.model:
            terms.add(r.model)
            terms.add(r.model.rstrip("/").rsplit("/", 1)[-1])
    return sorted((t for t in terms if len(t) >= 2), key=len, reverse=True)


def _is_identifier_like(term: str) -> bool:
    """Terms with a digit, ``_``, ``-``, ``/`` or ``.`` cannot be ordinary words; plain words such as a ``Base`` label
    are only forbidden in the prompt template, not redacted from translated dialogue."""
    return bool(re.search(r"[\d_\-/.]", term))


def redact(text: str, terms: Sequence[str]) -> tuple[str, int]:
    count = 0
    for term in terms:
        if not _is_identifier_like(term):
            continue
        text, n = re.subn(re.escape(term), "[redacted]", text, flags=re.IGNORECASE)
        count += n
    text, n = FAMILY_TERMS.subn("[redacted]", text)
    return text, count + n


def _speaker(scene: ComicScene, speaker: str | None) -> str:
    if not speaker:
        return "-"
    for c in scene.characters:
        if c.id == speaker:
            return c.name_en or c.id
    return speaker


def render_source(scene: ComicScene) -> str:
    lines = [f"Source language: {scene.source_lang}. Target language: {scene.target_lang}. Genre: {scene.genre}."]
    if scene.panel_summary:
        lines.append(f"Page summary: {scene.panel_summary}")
    if scene.characters:
        lines.append("Characters: " + "; ".join(
            f"{c.name_en or c.id} ({c.name_src}, speech style: {c.speech_style})" for c in scene.characters))
    if scene.glossary_seed:
        lines.append("Locked glossary: " + "; ".join(f"{k} = {v}" for k, v in scene.glossary_seed.items()))
    lines.append("")
    lines.append("Source lines (id, kind, speaker, bubble budget in characters, text):")
    for b in sorted(scene.bubbles, key=lambda b: b.order):
        extra = f", honorific {b.honorific_level}" if b.honorific_level else ""
        lines.append(f"[{b.id}] {b.kind}, speaker {_speaker(scene, b.speaker)}{extra}, budget {b.char_budget}: "
                     f"{b.text_src}")
    for s in sorted(scene.sfx, key=lambda s: s.order):
        lines.append(f"[{s.id}] sound effect, budget {s.char_budget}: {s.text_src}")
    return "\n".join(lines)


def render_candidate(scene: ComicScene, cand: Candidate, terms: Sequence[str]) -> tuple[str, int]:
    if cand.empty:
        return "(empty: this candidate returned no final answer)", 0
    if cand.status == "unparseable":
        raw = cand.raw if len(cand.raw) <= RAW_OUTPUT_LIMIT else cand.raw[:RAW_OUTPUT_LIMIT] + " ...[truncated]"
        raw, n = redact(raw, terms)
        return "(no parseable localization JSON; raw output shown)\n" + raw, n
    lines = [] if cand.valid else ["(not a clean JSON answer; lines recovered from it)"]
    redactions = 0
    budgets = {b.id: b.char_budget for b in scene.bubbles} | {s.id: s.char_budget for s in scene.sfx}
    order = [b.id for b in sorted(scene.bubbles, key=lambda b: b.order)] + \
            [s.id for s in sorted(scene.sfx, key=lambda s: s.order)]
    for item_id in order:
        if item_id not in cand.items:
            lines.append(f"[{item_id}] (missing)")
            continue
        text, n = redact(cand.items[item_id], terms)
        redactions += n
        lines.append(f"[{item_id}] ({len(cand.items[item_id])}/{budgets[item_id]} chars) {text}")
    for item_id, raw_text in cand.items.items():
        if item_id not in budgets:
            text, n = redact(raw_text, terms)
            redactions += n
            lines.append(f"[{item_id}] (unexpected id) {text}")
    return "\n".join(lines), redactions


def position_flip(seed: int, scene_id: str, judge: str) -> bool:
    """True when report B is shown as Candidate 1. Deterministic per ``(seed, scene_id, judge)``."""
    return hashlib.sha256(f"{seed}|{scene_id}|{judge}".encode()).digest()[0] & 1 == 1


PROMPT_TEMPLATE = ("{source}\n\n=== Candidate 1 ===\n{first}\n\n=== Candidate 2 ===\n{second}\n\n"
                   "Score both candidates and pick the winner. Reply with the JSON object only.")


def build_prompt(scene: ComicScene, first: Candidate, second: Candidate, terms: Sequence[str]) -> tuple[str, int]:
    c1, n1 = render_candidate(scene, first, terms)
    c2, n2 = render_candidate(scene, second, terms)
    return PROMPT_TEMPLATE.format(source=render_source(scene), first=c1, second=c2), n1 + n2


def check_blind(scene: ComicScene, first: Candidate, second: Candidate, terms: Sequence[str]) -> list[str]:
    """Identifiers a judge could see. Everything we write (system prompt, template, source scene) is checked against
    every term; the candidates' own translated text only against identifier-like terms, since a plain word such as
    ``base`` in dialogue says nothing about where the candidate came from."""
    ours = JUDGE_SYSTEM + "\n" + PROMPT_TEMPLATE.format(source=render_source(scene), first="", second="")
    theirs = render_candidate(scene, first, terms)[0] + "\n" + render_candidate(scene, second, terms)[0]
    return find_leaks(ours, terms) + find_leaks(theirs, terms, plain_words=False)


def find_leaks(text: str, terms: Sequence[str], plain_words: bool = True) -> list[str]:
    """Identifiers present in a judge-facing text. Identifier-like terms match case-insensitively anywhere; plain-word
    terms (``plain_words``) match case-insensitively as whole words."""
    leaks = []
    for term in terms:
        if _is_identifier_like(term):
            if term.lower() in text.lower():
                leaks.append(term)
        elif plain_words and re.search(rf"(?i)\b{re.escape(term)}\b", text):
            leaks.append(term)
    leaks += sorted({m.group(0) for m in FAMILY_TERMS.finditer(text)})
    return leaks


# --- judge verdicts -------------------------------------------------------------------------------------------------


def parse_judgment(text: str) -> dict[str, Any]:
    """The judge's JSON object, validated: 1-5 integer scores for both candidates on every criterion, a winner in
    ``WINNERS`` and a justification string. Raises ``ValueError`` otherwise."""
    body = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", body, flags=re.DOTALL)
    if fence:
        body = fence.group(1)
    start, end = body.find("{"), body.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in judge reply")
    data = json.loads(body[start:end + 1])
    out: dict[str, Any] = {}
    for cand in ("candidate_1", "candidate_2"):
        scores = data.get(cand)
        if not isinstance(scores, dict):
            raise ValueError(f"missing scores for {cand}")  # noqa: TRY004 - a malformed reply, retried
        out[cand] = {}
        for crit in CRITERIA:
            value = scores.get(crit)
            if isinstance(value, str) and value.strip().isdigit():
                value = int(value.strip())
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 5:
                raise ValueError(f"bad {crit} score for {cand}: {value!r}")
            out[cand][crit] = value
    winner = str(data.get("winner", "")).strip().lower().replace(" ", "_")
    if winner not in WINNERS:
        raise ValueError(f"bad winner {data.get('winner')!r}")
    out["winner"] = winner
    out["justification"] = str(data.get("justification", "")).strip()
    return out


def unswap(winner: str, flipped: bool) -> str:
    """Map a positional winner back to report A/B: ``a``, ``b`` or ``tie``."""
    if winner == "tie":
        return "tie"
    shown_first = "b" if flipped else "a"
    shown_second = "a" if flipped else "b"
    return shown_first if winner == "candidate_1" else shown_second


# --- OpenRouter client ----------------------------------------------------------------------------------------------


class BudgetExceeded(RuntimeError):
    pass


class HTTPStatusError(RuntimeError):
    def __init__(self, status: int):
        super().__init__(f"HTTP {status}")
        self.status = status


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


@dataclass
class CallResult:
    content: str
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cost_usd: float
    cost_source: str  # openrouter | estimated
    cached: bool = False


class OpenRouterJury:
    """Thread-safe chat client with a disk cache, retries with exponential backoff and a hard spend ceiling."""

    def __init__(self, api_key: str, *, cache_dir: Path | None, max_cost_usd: float, max_retries: int,
                 timeout: float, max_tokens: int, reasoning_effort: str | None,
                 pricing: dict[str, tuple[float, float]] | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        self._api_key = api_key
        self.cache_dir = cache_dir
        self.max_cost_usd = max_cost_usd
        self.max_retries = max_retries
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.pricing = pricing or {}
        self._sleep = sleep
        self._lock = threading.Lock()
        self.spent_usd = 0.0
        self.stats = Counter()

    def payload(self, model: str, prompt: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "usage": {"include": True},
        }
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort, "exclude": True}
        return body

    def cache_key(self, payload: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        if self.cache_dir is None:
            return None
        path = self.cache_dir / f"{key}.json"
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _cache_put(self, key: str, entry: dict[str, Any]) -> None:
        if self.cache_dir is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_dir / f".{key}.{threading.get_ident()}.tmp"
        tmp.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.cache_dir / f"{key}.json")

    def _charge(self, usd: float) -> None:
        with self._lock:
            self.spent_usd += usd

    def _reserve_check(self) -> None:
        with self._lock:
            if self.spent_usd >= self.max_cost_usd:
                raise BudgetExceeded(f"spend ceiling ${self.max_cost_usd:.2f} reached")

    def _result(self, model: str, body: dict[str, Any], cached: bool) -> CallResult:
        choice = (body.get("choices") or [{}])[0]
        content = ((choice.get("message") or {}).get("content") or "")
        if isinstance(content, list):
            content = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        usage = body.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        reasoning = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
        if usage.get("cost") is not None:
            cost, source = float(usage["cost"]), "openrouter"
        else:
            pin, pout = self.pricing.get(model, (0.0, 0.0))
            cost, source = prompt_tokens * pin + completion_tokens * pout, "estimated"
        return CallResult(str(content), str(body.get("model") or model), str(body.get("provider") or ""),
                          prompt_tokens, completion_tokens, reasoning, cost, source, cached)

    def judge(self, model: str, prompt: str) -> tuple[dict[str, Any], CallResult, int]:
        """``(judgment, last call, attempts)``; a malformed judge reply is retried like a transient error."""
        payload = self.payload(model, prompt)
        key = self.cache_key(payload)
        cached = self._cache_get(key)
        if cached is not None:
            result = self._result(model, cached, cached=True)
            try:
                with self._lock:
                    self.stats["cache_hits"] += 1
                return parse_judgment(result.content), result, 0
            except (ValueError, json.JSONDecodeError):
                pass  # a stale or bad entry is re-requested below
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json",
                   "X-Title": "comic localization blind jury (diagnostic)"}
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._reserve_check()
            with self._lock:
                self.stats["requests"] += 1
            try:
                status, body = HTTP_POST(f"{OPENROUTER_URL}/chat/completions", headers, payload, self.timeout)
                if status != 200 or not isinstance(body, dict):
                    raise HTTPStatusError(status)
                if body.get("error"):
                    code = int((body["error"] or {}).get("code") or 0) if isinstance(body["error"], dict) else 0
                    raise HTTPStatusError(code or 502)
                result = self._result(model, body, cached=False)
                self._charge(result.cost_usd)
                with self._lock:
                    self.stats["billed_calls"] += 1
                judgment = parse_judgment(result.content)
                self._cache_put(key, body)
                return judgment, result, attempt + 1
            except HTTPStatusError as exc:
                last = exc
                if exc.status not in RETRYABLE:
                    raise
            except (ValueError, json.JSONDecodeError) as exc:
                last = ValueError(f"malformed judge reply: {str(exc)[:160]}")
                with self._lock:
                    self.stats["malformed_replies"] += 1
            except Exception as exc:  # noqa: BLE001 - connection errors and timeouts are retried
                last = RuntimeError(type(exc).__name__)
            if attempt < self.max_retries:
                with self._lock:
                    self.stats["retries"] += 1
                self._sleep(min(30.0, 1.5 * (2 ** attempt)) + random.random())
        assert last is not None
        raise last


# --- run ------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Task:
    pair_index: int
    scene_id: str
    judge: str
    flipped: bool
    prompt: str
    redactions: int


@dataclass
class Verdict:
    pair_index: int
    scene_id: str
    judge: str
    flipped: bool
    winner_shown: str | None = None
    winner: str | None = None  # a | b | tie, mapped back from the blind positions
    scores_a: dict[str, int] | None = None
    scores_b: dict[str, int] | None = None
    justification: str = ""
    returned_model: str = ""
    provider: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    cost_source: str = ""
    cached: bool = False
    attempts: int = 0
    error: str | None = None


def plan_tasks(pairs: Sequence[tuple[Report, Report]], scenes: dict[str, ComicScene], scene_ids: Sequence[str],
               judges: Sequence[str], position_seed: int, terms: Sequence[str]) -> list[Task]:
    tasks: list[Task] = []
    for p, (rep_a, rep_b) in enumerate(pairs):
        for sid in scene_ids:
            cand_a, cand_b = make_candidate(rep_a.answers[sid]), make_candidate(rep_b.answers[sid])
            for judge in judges:
                flipped = position_flip(position_seed, sid, judge)
                first, second = (cand_b, cand_a) if flipped else (cand_a, cand_b)
                prompt, redactions = build_prompt(scenes[sid], first, second, terms)
                leaks = check_blind(scenes[sid], first, second, terms)
                if leaks:
                    raise RuntimeError(f"blinding failure on {sid}: identifiers in the judge prompt: {leaks}")
                tasks.append(Task(p, sid, judge, flipped, prompt, redactions))
    return tasks


def run_tasks(tasks: Sequence[Task], jury: OpenRouterJury, concurrency: int, progress: bool = True) -> list[Verdict]:
    def one(task: Task) -> Verdict:
        v = Verdict(task.pair_index, task.scene_id, task.judge, task.flipped)
        try:
            judgment, result, attempts = jury.judge(task.judge, task.prompt)
        except Exception as exc:  # noqa: BLE001 - one failed judgment is a missing vote, not a crashed run
            v.error = str(exc)[:200]
            return v
        first, second = judgment["candidate_1"], judgment["candidate_2"]
        v.winner_shown = judgment["winner"]
        v.winner = unswap(judgment["winner"], task.flipped)
        v.scores_a, v.scores_b = (second, first) if task.flipped else (first, second)
        v.justification = judgment["justification"]
        v.returned_model, v.provider = result.model, result.provider
        v.prompt_tokens, v.completion_tokens = result.prompt_tokens, result.completion_tokens
        v.reasoning_tokens, v.cost_usd, v.cost_source = result.reasoning_tokens, result.cost_usd, result.cost_source
        v.cached, v.attempts = result.cached, attempts
        return v

    out: list[Verdict] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [pool.submit(one, t) for t in tasks]
        for n, fut in enumerate(as_completed(futures), 1):
            out.append(fut.result())
            if progress and (n % 30 == 0 or n == len(tasks)):
                print(f"  {n}/{len(tasks)} judged, {sum(v.error is not None for v in out)} failed, "
                      f"${jury.spent_usd:.3f} spent this run", flush=True)
    order = {(t.pair_index, t.scene_id, t.judge): i for i, t in enumerate(tasks)}
    return sorted(out, key=lambda v: order[(v.pair_index, v.scene_id, v.judge)])


# --- statistics -----------------------------------------------------------------------------------------------------


def tally(verdicts: Sequence[str]) -> dict[str, Any]:
    """Win/tie/loss for side A over ``a``/``tie``/``b`` verdicts."""
    n = len(verdicts)
    c = Counter(verdicts)

    def rate(x: int) -> float | None:
        return round(x / n, 4) if n else None

    return {
        "n": n,
        "a_wins": c["a"], "ties": c["tie"], "b_wins": c["b"],
        "a_win_rate": rate(c["a"]), "tie_rate": rate(c["tie"]), "b_win_rate": rate(c["b"]),
        "a_score": round((c["a"] + 0.5 * c["tie"]) / n, 4) if n else None,  # ties count half
    }


def majority(votes: Sequence[str]) -> tuple[str, bool]:
    """``(verdict, split)``: the verdict at least half the judges (and more than one when several voted) agree on,
    else ``tie`` with ``split=True``."""
    if not votes:
        return "tie", True
    top, count = Counter(votes).most_common(1)[0]
    if len(votes) == 1 or count * 2 > len(votes):
        return top, False
    return "tie", True


def fleiss_kappa(table: Sequence[Sequence[int]]) -> float | None:
    """Fleiss' kappa for an ``items x categories`` count table with the same number of raters per item."""
    rows = [list(r) for r in table if sum(r) > 0]
    if not rows:
        return None
    n = sum(rows[0])
    if n < 2 or any(sum(r) != n for r in rows):
        raise ValueError("every item needs the same number (>= 2) of ratings")
    big_n, k = len(rows), len(rows[0])
    p_i = [(sum(x * x for x in r) - n) / (n * (n - 1)) for r in rows]
    p_bar = sum(p_i) / big_n
    p_j = [sum(r[j] for r in rows) / (big_n * n) for j in range(k)]
    p_e = sum(p * p for p in p_j)
    if p_e >= 1.0:
        return 1.0 if p_bar >= 1.0 else None
    return round((p_bar - p_e) / (1 - p_e), 4)


def agreement(by_scene: dict[str, dict[str, str]], judges: Sequence[str]) -> dict[str, Any]:
    """Pairwise percent agreement and Fleiss' kappa over scenes every judge rated."""
    pairwise = {}
    for j1, j2 in combinations(judges, 2):
        both = [s for s, v in by_scene.items() if j1 in v and j2 in v]
        agree = sum(by_scene[s][j1] == by_scene[s][j2] for s in both)
        pairwise[f"{j1} | {j2}"] = {"n": len(both), "agreement": round(agree / len(both), 4) if both else None}
    full = [s for s, v in by_scene.items() if all(j in v for j in judges)]
    table = [[sum(by_scene[s][j] == cat for j in judges) for cat in VERDICTS] for s in full]
    unanimous = sum(max(r) == len(judges) for r in table)
    return {
        "categories": list(VERDICTS),
        "pairwise": pairwise,
        "mean_pairwise_agreement": round(sum(p["agreement"] for p in pairwise.values() if p["agreement"] is not None)
                                         / max(1, sum(p["agreement"] is not None for p in pairwise.values())), 4),
        "fleiss_kappa": fleiss_kappa(table) if len(judges) >= 2 else None,
        "n_scenes_all_judges": len(full),
        "unanimous_rate": round(unanimous / len(full), 4) if full else None,
    }


def _mean_scores(rows: Sequence[dict[str, int]]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for crit in CRITERIA:
        vals = [r[crit] for r in rows]
        out[crit] = round(sum(vals) / len(vals), 3) if vals else None
    vals = [sum(r[c] for c in CRITERIA) / len(CRITERIA) for r in rows]
    out["overall"] = round(sum(vals) / len(vals), 3) if vals else None
    return out


def summarize_pair(rep_a: Report, rep_b: Report, scene_ids: Sequence[str], scenes: dict[str, ComicScene],
                   verdicts: Sequence[Verdict], judges: Sequence[str]) -> dict[str, Any]:
    lang = {sid: scenes[sid].source_lang for sid in scene_ids}
    cands = {sid: (make_candidate(rep_a.answers[sid]), make_candidate(rep_b.answers[sid])) for sid in scene_ids}
    valid_ids = {sid for sid, (a, b) in cands.items() if a.valid and b.valid}
    by_scene: dict[str, dict[str, str]] = {sid: {} for sid in scene_ids}
    for v in verdicts:
        if v.winner is not None:
            by_scene[v.scene_id][v.judge] = v.winner

    def rates(ids: Sequence[str], pick: Callable[[str], str | None]) -> dict[str, Any]:
        votes = [x for x in (pick(s) for s in ids) if x is not None]
        out = tally(votes)
        out["per_language"] = {
            lg: tally([x for x in (pick(s) for s in ids if lang[s] == lg) if x is not None]) for lg in LANGUAGES}
        return out

    per_judge = {}
    for judge in judges:
        jv = [v for v in verdicts if v.judge == judge]
        ok = [v for v in jv if v.winner is not None]
        shown_first = sum(v.winner_shown == "candidate_1" for v in ok)
        shown_second = sum(v.winner_shown == "candidate_2" for v in ok)
        per_judge[judge] = {
            "all_scenes": rates(scene_ids, lambda s, j=judge: by_scene[s].get(j)),
            "valid_only": rates([s for s in scene_ids if s in valid_ids], lambda s, j=judge: by_scene[s].get(j)),
            "mean_scores": {"a": _mean_scores([v.scores_a for v in ok if v.scores_a]),
                            "b": _mean_scores([v.scores_b for v in ok if v.scores_b])},
            "position_bias": {"picked_candidate_1": shown_first, "picked_candidate_2": shown_second,
                              "a_shown_first": sum(not v.flipped for v in jv)},
            "failed_calls": sum(v.error is not None for v in jv),
            "cost_usd": round(sum(v.cost_usd for v in jv), 6),
        }

    maj = {sid: majority(list(by_scene[sid].values())) for sid in scene_ids}
    empty_auto_loss = {}
    for sid, (a, b) in cands.items():
        empty_auto_loss[sid] = "a" if a.empty and not b.empty else "b" if b.empty and not a.empty else None
    rule_scenes = [s for s in scene_ids if empty_auto_loss[s]]
    judged_like_rule = sum(maj[s][0] == ("b" if empty_auto_loss[s] == "a" else "a") for s in rule_scenes)

    scene_rows = []
    for sid in scene_ids:
        a, b = cands[sid]
        scene_rows.append({
            "scene_id": sid, "lang": lang[sid],
            "a_status": a.status, "b_status": b.status, "both_valid": sid in valid_ids,
            "empty_auto_loss": empty_auto_loss[sid],
            "majority": maj[sid][0], "majority_split": maj[sid][1],
            "votes": {j: by_scene[sid].get(j) for j in judges},
        })
    return {
        "labels": {"a": rep_a.label, "b": rep_b.label},
        "reports": {"a": {"label": rep_a.label, "path": rep_a.path, "model": rep_a.model},
                    "b": {"label": rep_b.label, "path": rep_b.path, "model": rep_b.model}},
        "candidate_status": {
            "a": dict(Counter(c[0].status for c in cands.values())),
            "b": dict(Counter(c[1].status for c in cands.values())),
            "n_both_valid": len(valid_ids),
        },
        "empty_handling": {
            "policy": "empty answers were sent to the judges as empty candidates (no automatic verdict); "
                      "empty_auto_loss marks the side a rule-based protocol would have failed",
            "n_empty_auto_loss_scenes": len(rule_scenes),
            "majority_agrees_with_empty_auto_loss": judged_like_rule,
        },
        "majority_vote": {
            "all_scenes": rates(scene_ids, lambda s: maj[s][0]),
            "valid_only": rates([s for s in scene_ids if s in valid_ids], lambda s: maj[s][0]),
            "split_decisions": sum(maj[s][1] for s in scene_ids),
        },
        "per_judge": per_judge,
        "agreement": {
            "all_scenes": agreement(by_scene, judges),
            "valid_only": agreement({s: by_scene[s] for s in scene_ids if s in valid_ids}, judges),
        },
        "scenes": scene_rows,
    }


# --- report ---------------------------------------------------------------------------------------------------------


def assert_no_secrets(text: str, secrets: Sequence[str]) -> None:
    for value in secrets:
        if len(value) >= 8 and value in text:
            raise RuntimeError("refusing to write the report: it contains a value from the env file")


def build_report(args: argparse.Namespace, pairs: Sequence[tuple[Report, Report]], judges: Sequence[str],
                 judge_meta: dict[str, Any], scene_ids: Sequence[str], scenes: dict[str, ComicScene],
                 tasks: Sequence[Task], verdicts: Sequence[Verdict], jury: OpenRouterJury, wall: float,
                 aligned: bool | None) -> dict[str, Any]:
    pair_out = []
    for p, (rep_a, rep_b) in enumerate(pairs):
        summary = summarize_pair(rep_a, rep_b, scene_ids, scenes, [v for v in verdicts if v.pair_index == p], judges)
        summary["judgments"] = [
            {k: v for k, v in asdict(x).items() if k != "pair_index"} for x in verdicts if x.pair_index == p]
        pair_out.append(summary)
    usage = {}
    for judge in judges:
        jv = [v for v in verdicts if v.judge == judge]
        usage[judge] = {
            "calls": len(jv), "cached": sum(v.cached for v in jv), "failed": sum(v.error is not None for v in jv),
            "prompt_tokens": sum(v.prompt_tokens for v in jv),
            "completion_tokens": sum(v.completion_tokens for v in jv),
            "reasoning_tokens": sum(v.reasoning_tokens for v in jv),
            "cost_usd": round(sum(v.cost_usd for v in jv), 6),
            "cost_sources": dict(Counter(v.cost_source for v in jv if v.cost_source)),
            "returned_models": dict(Counter(v.returned_model for v in jv if v.returned_model)),
            "providers": dict(Counter(v.provider for v in jv if v.provider)),
        }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": "Diagnostic side-study for the Best Use of OpenRouter track: a blind, position-debiased "
                   "multi-family LLM jury over saved held-out eval answers. Not the official benchmark: "
                   "comicloc/eval/run_eval.py stays keyless and no frozen eval file was modified.",
        "protocol": {
            "blind": "judge prompts contain the source scene and two anonymous candidates only; every prompt was "
                     "checked for report labels, model ids, report paths and family/pipeline terms before sending",
            "position_debiasing": "sha256(position_seed|scene_id|judge_model) low bit decides whether report B is "
                                  "shown as Candidate 1; verdicts are mapped back to A/B",
            "position_seed": args.position_seed,
            "criteria": list(CRITERIA),
            "scale": "1-5 per criterion per candidate; winner candidate_1 | candidate_2 | tie",
            "reference_free": True,
            "majority_vote": "verdict shared by more than half the judges that returned one; otherwise tie (split)",
            "agreement": "pairwise percent agreement and Fleiss' kappa over {a, tie, b}",
            "judge_system_prompt_sha256": hashlib.sha256(JUDGE_SYSTEM.encode()).hexdigest(),
            "temperature": 0,
            "max_tokens": args.max_tokens,
            "reasoning_effort": args.reasoning_effort,
            "redactions_in_candidate_text": sum(t.redactions for t in tasks),
        },
        "judges": [{"model": j, **judge_meta.get(j, {})} for j in judges],
        "sample": {
            "scenes_file": args.scenes,
            "eval_seed": args.eval_seed,
            "sample_seed": args.sample_seed,
            "per_language": args.per_language,
            "n_scenes": len(scene_ids),
            "languages": {lg: sum(scenes[s].source_lang == lg for s in scene_ids) for lg in LANGUAGES},
            "aligned_with": args.align_with or None,
            "aligned": aligned,
            "scene_ids": list(scene_ids),
        },
        "usage": {
            "judge_calls": len(tasks),
            "billed_requests": jury.stats["billed_calls"],
            "http_requests": jury.stats["requests"],
            "cache_hits": jury.stats["cache_hits"],
            "retries": jury.stats["retries"],
            "malformed_replies": jury.stats["malformed_replies"],
            "failed_judgments": sum(v.error is not None for v in verdicts),
            "cost_usd_this_run": round(jury.spent_usd, 6),
            "cost_usd_recorded": round(sum(v.cost_usd for v in verdicts), 6),
            "max_cost_usd": args.max_cost_usd,
            "wall_seconds": round(wall, 1),
            "per_judge": usage,
        },
        "pairs": pair_out,
    }


# --- CLI ------------------------------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--pair", action="append", help="A_LABEL=PATH::B_LABEL=PATH (repeatable)")
    p.add_argument("--report-a", action="append", help="LABEL=PATH of side A; pairs with the same-index --report-b")
    p.add_argument("--report-b", action="append", help="LABEL=PATH of side B")
    p.add_argument("--judge", action="append", help=f"OpenRouter model id (repeatable; default {list(DEFAULT_JUDGES)})")
    p.add_argument("--scenes", default=DEFAULT_SCENES)
    p.add_argument("--eval-seed", type=int, default=42, help="which eval seed's answers to judge")
    p.add_argument("--sample-seed", type=int, default=42)
    p.add_argument("--per-language", type=int, default=20)
    p.add_argument("--position-seed", type=int, default=42)
    p.add_argument("--align-with", default=DEFAULT_ALIGN, help="report whose sample.scene_ids must match ('' skips)")
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--max-retries", type=int, default=4)
    p.add_argument("--timeout", type=float, default=180.0)
    p.add_argument("--max-tokens", type=int, default=4000)
    p.add_argument("--reasoning-effort", default="low", help="OpenRouter reasoning effort ('' to omit)")
    p.add_argument("--max-cost-usd", type=float, default=HARD_COST_CEILING_USD)
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--env-file", default=".env")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--dry-run", action="store_true", help="build the sample and blind prompts; no network, no key")
    args = p.parse_args(argv)
    if not 0 < args.max_cost_usd <= HARD_COST_CEILING_USD:
        p.error(f"--max-cost-usd must be in (0, {HARD_COST_CEILING_USD}]")
    if bool(args.report_a) != bool(args.report_b) or len(args.report_a or []) != len(args.report_b or []):
        p.error("--report-a and --report-b must be given the same number of times")
    if not 0 <= args.max_retries <= 8:
        p.error("--max-retries must be in [0, 8]")
    return args


def resolve_pairs(args: argparse.Namespace) -> list[tuple[tuple[str, str], tuple[str, str]]]:
    specs = [parse_pair(v) for v in (args.pair or [])]
    specs += [(parse_labeled(a), parse_labeled(b)) for a, b in zip(args.report_a or [], args.report_b or [])]
    return specs or [parse_pair(v) for v in DEFAULT_PAIRS]


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    judges = list(dict.fromkeys(args.judge or DEFAULT_JUDGES))
    loaded: dict[tuple[str, str], Report] = {}
    pairs: list[tuple[Report, Report]] = []
    for (la, pa), (lb, pb) in resolve_pairs(args):
        for key in ((la, pa), (lb, pb)):
            if key not in loaded:
                loaded[key] = load_report(key[0], key[1], args.eval_seed)
        pairs.append((loaded[(la, pa)], loaded[(lb, pb)]))
    reports = list(loaded.values())
    scenes = load_scenes(REPO / args.scenes)
    common = set(scenes).intersection(*(set(r.answers) for r in reports))
    scene_ids = stratified_sample(scenes, common, args.per_language, args.sample_seed)

    aligned: bool | None = None
    if args.align_with:
        align_path = REPO / args.align_with
        if align_path.is_file():
            ref_ids = json.loads(align_path.read_text(encoding="utf-8"))["sample"]["scene_ids"]
            aligned = ref_ids == scene_ids
            if not aligned:
                print(f"warning: the sample differs from {args.align_with}", file=sys.stderr)

    terms = forbidden_terms(reports)
    tasks = plan_tasks(pairs, scenes, scene_ids, judges, args.position_seed, terms)
    est_chars = sum(len(JUDGE_SYSTEM) + len(t.prompt) for t in tasks)
    print(f"jury plan: {len(pairs)} pair(s) x {len(scene_ids)} scenes x {len(judges)} judges = {len(tasks)} judge "
          f"calls, ~{est_chars // 1000}k prompt chars, sample aligned with {args.align_with or '-'}: {aligned}")

    if args.dry_run:
        flips = Counter(t.flipped for t in tasks)
        print(json.dumps({
            "pairs": [[a.label, b.label] for a, b in pairs], "judges": judges, "scene_ids": scene_ids,
            "b_shown_first": flips[True], "a_shown_first": flips[False],
            "redactions": sum(t.redactions for t in tasks),
        }, indent=1))
        print("--- example blind prompt (first task) ---")
        print(tasks[0].prompt)
        return 0

    env_file = read_env_file(REPO / args.env_file)
    api_key = (os.environ.get("OPENROUTER_API_KEY") or env_file.get("OPENROUTER_API_KEY") or "").strip()
    if not api_key:
        print(f"missing OPENROUTER_API_KEY (set it in the environment or {args.env_file})", file=sys.stderr)
        return 2

    live = fetch_live_models()
    judge_meta: dict[str, Any] = {}
    pricing: dict[str, tuple[float, float]] = {}
    for judge in judges:
        if judge not in live:
            print(f"judge model {judge!r} is not live on OpenRouter", file=sys.stderr)
            return 2
        price = live[judge].get("pricing") or {}
        pin, pout = float(price.get("prompt") or 0), float(price.get("completion") or 0)
        pricing[judge] = (pin, pout)
        judge_meta[judge] = {
            "family": judge.split("/", 1)[0],
            "name": live[judge].get("name"),
            "context_length": live[judge].get("context_length"),
            "usd_per_million_prompt_tokens": round(pin * 1e6, 4),
            "usd_per_million_completion_tokens": round(pout * 1e6, 4),
        }
    if len({m["family"] for m in judge_meta.values()}) < len(judges):
        print("warning: judges are not from distinct families", file=sys.stderr)

    cache_dir = None if args.no_cache else Path(args.cache_dir).expanduser()
    if cache_dir is not None and REPO in cache_dir.resolve().parents:
        print("--cache-dir must be outside the repository", file=sys.stderr)
        return 2
    jury = OpenRouterJury(api_key, cache_dir=cache_dir, max_cost_usd=args.max_cost_usd,
                          max_retries=args.max_retries, timeout=args.timeout, max_tokens=args.max_tokens,
                          reasoning_effort=args.reasoning_effort or None, pricing=pricing)
    start = time.monotonic()
    verdicts = run_tasks(tasks, jury, args.concurrency)
    wall = time.monotonic() - start
    report = build_report(args, pairs, judges, judge_meta, scene_ids, scenes, tasks, verdicts, jury, wall, aligned)
    text = json.dumps(report, indent=1, ensure_ascii=False) + "\n"
    assert_no_secrets(text, [*env_file.values(), api_key])
    out = REPO / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    for pair in report["pairs"]:
        print(f"\n{pair['labels']['a']} (A) vs {pair['labels']['b']} (B)")
        print(json.dumps({"majority_vote": {k: pair["majority_vote"][k] for k in ("all_scenes", "valid_only")},
                          "per_judge": {j: pair["per_judge"][j]["all_scenes"] for j in judges},
                          "fleiss_kappa": pair["agreement"]["all_scenes"]["fleiss_kappa"]}, indent=1))
    print(json.dumps(report["usage"], indent=1))
    print(f"wrote {out}")
    return 0 if report["usage"]["failed_judgments"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
