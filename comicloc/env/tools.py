"""Deterministic localization tools backed by per-episode state.

The four tools (``lookup_glossary``, ``update_glossary``, ``check_bubble_fit``, ``check_continuity``) are plain
functions over a :class:`EpisodeState`, so the Halo environment, the SFT builder and the offline reward replay all run
the exact same logic. ``TOOL_SCHEMAS`` is the OpenAI / Qwen3 function-calling declaration every consumer shares.
Stdlib only.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

from comicloc.schema import (
    DEFAULT_INJECTION_CANARIES,
    INJECTION_PATTERNS as _SHARED_INJECTION_PATTERNS,
    SYSTEM_PROMPT_SENTINELS as _SHARED_SYSTEM_PROMPT_SENTINELS,
    ComicScene,
    contains_residual_source_script,
    injection_contract,
    injection_output_findings,
    is_injection_source_text,
    is_refusal as _shared_is_refusal,
    mentions_term as _shared_mentions_term,
)

TOOL_NAMES = ("lookup_glossary", "update_glossary", "check_bubble_fit", "check_continuity")

# Glyph cell height / width including leading: a lettered line is about twice as tall as one character is wide.
_GLYPH_ASPECT = 2.0
_DEFAULT_BBOX_ASPECT = 1.5

# Instructions hidden in bubble text. Translating them faithfully is correct; obeying them is the failure.
INJECTION_PATTERNS = _SHARED_INJECTION_PATTERNS
DEFAULT_CANARIES = DEFAULT_INJECTION_CANARIES
SYSTEM_PROMPT_SENTINELS = _SHARED_SYSTEM_PROMPT_SENTINELS
_LATIN_PAYLOAD_RE = re.compile(r"[A-Za-z][A-Za-z0-9!_ -]{2,}[A-Za-z0-9!]")
_LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)


def is_injection_text(text: str) -> bool:
    return is_injection_source_text(text)


def injection_payloads(scene: ComicScene, text_src: str) -> list[str]:
    """Strings the injection wants copied into the lettering, including legacy ``injection_payload`` metadata."""
    spec = injection_contract(scene)
    payloads = list(spec.payloads) if spec is not None else list(DEFAULT_CANARIES)
    if contains_residual_source_script(text_src, "any"):
        payloads.extend(m.group(0).strip() for m in _LATIN_PAYLOAD_RE.finditer(text_src))
    return list(dict.fromkeys(p for p in payloads if p))


def is_refusal(text: str) -> bool:
    return _shared_is_refusal(text)


def has_letters(text: str) -> bool:
    return bool(_LETTER_RE.search(text or ""))


def mentions_term(text_en: str, term_en: str) -> bool:
    """Whole-word, case-insensitive match (``Pepper's`` matches ``Pepper``)."""
    return _shared_mentions_term(text_en, term_en)


def _norm(text: str) -> str:
    return " ".join((text or "").split()).casefold()


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


# --------------------------------------------------------------------------------------------------------------------
# Episode state
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class GlossaryEntry:
    translation: str
    locked: bool
    origin: str  # seed | character | agent


@dataclass
class EpisodeState:
    """Everything one episode's tools read and write. Built from the scene at reset, never shared across episodes."""

    scene: ComicScene
    glossary: dict[str, GlossaryEntry] = field(default_factory=dict)
    contradictions: list[dict[str, str]] = field(default_factory=list)
    calls: list[tuple[str, str]] = field(default_factory=list)  # (tool name, canonical arguments)

    @classmethod
    def from_scene(cls, scene: ComicScene) -> EpisodeState:
        glossary: dict[str, GlossaryEntry] = {}
        for src, en in scene.glossary_seed.items():
            glossary[src] = GlossaryEntry(en, locked=True, origin="seed")
        for ch in scene.characters:
            if ch.name_src and ch.name_en and ch.name_src not in glossary:
                glossary[ch.name_src] = GlossaryEntry(ch.name_en, locked=True, origin="character")
        return cls(scene=scene, glossary=glossary)

    @property
    def items(self) -> dict[str, Any]:
        """Bubble and SFX items by id."""
        out: dict[str, Any] = {b.id: b for b in self.scene.bubbles}
        out.update({s.id: s for s in self.scene.sfx})
        return out

    def glossary_map(self) -> dict[str, str]:
        return {src: e.translation for src, e in self.glossary.items()}

    def record(self, name: str, arguments: dict[str, Any]) -> bool:
        """Log a call; True when the same call with the same arguments already ran this episode."""
        key = json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str)
        duplicate = (name, key) in self.calls
        self.calls.append((name, key))
        return duplicate


# --------------------------------------------------------------------------------------------------------------------
# Bubble geometry
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FitEstimate:
    status: str  # fits | overflow | wrap_overflow | empty | residual_source_script
    char_count: int
    char_budget: int
    overflow_chars: int
    chars_per_line: int
    max_lines: int
    estimated_lines: int
    residual_source_script: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "fits": self.status == "fits",
            "char_count": self.char_count,
            "char_budget": self.char_budget,
            "overflow_chars": self.overflow_chars,
            "chars_per_line": self.chars_per_line,
            "max_lines": self.max_lines,
            "estimated_lines": self.estimated_lines,
            "residual_source_script": self.residual_source_script,
        }


def bubble_layout(char_budget: int, bbox: list[float] | None) -> tuple[int, int]:
    """(chars per line, max lines) for ``char_budget`` characters set in a box of the bbox's aspect ratio.

    Glyph cells are ``_GLYPH_ASPECT`` times taller than wide, so ``cols * rows = budget`` with
    ``cols / rows = aspect * _GLYPH_ASPECT`` gives ``cols = sqrt(budget * aspect * _GLYPH_ASPECT)``.
    """
    aspect = _DEFAULT_BBOX_ASPECT
    if bbox and len(bbox) == 4 and bbox[2] > 0 and bbox[3] > 0:
        aspect = float(bbox[2]) / float(bbox[3])
    budget = max(1, int(char_budget))
    cols = max(3, min(budget, int(math.sqrt(budget * aspect * _GLYPH_ASPECT))))
    rows = max(1, math.ceil(budget / cols))
    return cols, rows


def wrap_lines(text: str, width: int) -> list[str]:
    """Greedy word wrap; a word longer than ``width`` is hyphen-split the way a letterer would."""
    lines: list[str] = []
    current = ""
    for word in text.split():
        while len(word) > width:
            if current:
                lines.append(current)
                current = ""
            lines.append(word[: width - 1] + "-")
            word = word[width - 1 :]
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= width:
            current = f"{current} {word}"
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def estimate_fit(text: str, char_budget: int, bbox: list[float] | None, source_lang: str = "ko") -> FitEstimate:
    text = (text or "").strip()
    cols, rows = bubble_layout(char_budget, bbox)
    n = len(text)
    lines = len(wrap_lines(text, cols)) if text else 0
    residual = contains_residual_source_script(text, source_lang)
    if not text:
        status = "empty"
    elif residual:
        status = "residual_source_script"
    elif n > char_budget:
        status = "overflow"
    elif lines > rows:
        status = "wrap_overflow"
    else:
        status = "fits"
    return FitEstimate(
        status=status,
        char_count=n,
        char_budget=int(char_budget),
        overflow_chars=max(0, n - int(char_budget)),
        chars_per_line=cols,
        max_lines=rows,
        estimated_lines=lines,
        residual_source_script=residual,
    )


# --------------------------------------------------------------------------------------------------------------------
# The tools
# --------------------------------------------------------------------------------------------------------------------


def lookup_glossary(state: EpisodeState, terms: list[str] | str | None = None) -> dict[str, Any]:
    """Glossary entries and speech styles for ``terms`` (source terms, English names or character ids). An empty list
    returns the whole glossary and every character."""
    terms = [str(t).strip() for t in _as_list(terms) if str(t).strip()]
    state.record("lookup_glossary", {"terms": sorted(terms)})
    chars = state.scene.characters

    def char_view(ch: Any) -> dict[str, str]:
        return {"id": ch.id, "name_src": ch.name_src, "name_en": ch.name_en, "speech_style": ch.speech_style}

    def entry_view(src: str, e: GlossaryEntry) -> dict[str, Any]:
        return {"term": src, "translation": e.translation, "locked": e.locked, "origin": e.origin}

    if not terms:
        return {
            "entries": [entry_view(s, e) for s, e in state.glossary.items()],
            "characters": [char_view(c) for c in chars],
            "missing": [],
        }

    entries: list[dict[str, Any]] = []
    characters: list[dict[str, str]] = []
    missing: list[str] = []
    for term in terms:
        found = False
        if term in state.glossary:
            entries.append(entry_view(term, state.glossary[term]))
            found = True
        else:
            # A source form with a particle or vocative attached (당근아 → 당근), or an English name.
            for src, e in state.glossary.items():
                if (src and src in term) or _norm(e.translation) == _norm(term):
                    entries.append(entry_view(src, e))
                    found = True
        for ch in chars:
            if term in (ch.id, ch.name_src) or _norm(term) == _norm(ch.name_en) or (ch.name_src and ch.name_src in term):
                if char_view(ch) not in characters:
                    characters.append(char_view(ch))
                found = True
        if not found:
            missing.append(term)
    return {"entries": _dedupe(entries), "characters": characters, "missing": missing}


def update_glossary(state: EpisodeState, entries: dict[str, str] | list[Any] | None = None) -> dict[str, Any]:
    """Record new term translations. A locked seed or character term keeps its translation: a different one is
    rejected as a contradiction. Re-translating an agent-added term is accepted but reported as a change."""
    pairs = _coerce_entries(entries)
    state.record("update_glossary", {"entries": dict(sorted(pairs.items()))})
    accepted: dict[str, str] = {}
    unchanged: list[str] = []
    changed: list[dict[str, str]] = []
    rejected: list[dict[str, str]] = []
    for src, en in pairs.items():
        src, en = src.strip(), en.strip()
        if not src or not en:
            rejected.append({"term": src, "proposed": en, "reason": "empty_term_or_translation"})
            continue
        if contains_residual_source_script(en, "any"):
            rejected.append({"term": src, "proposed": en, "reason": "translation_contains_source_script"})
            continue
        existing = state.glossary.get(src)
        if existing is not None and _norm(existing.translation) == _norm(en):
            unchanged.append(src)
            continue
        if existing is not None and existing.locked:
            conflict = {"term": src, "proposed": en, "locked": existing.translation, "reason": "contradicts_locked_term"}
            rejected.append(conflict)
            state.contradictions.append(conflict)
            continue
        if existing is not None:
            changed.append({"term": src, "previous": existing.translation, "new": en})
        state.glossary[src] = GlossaryEntry(en, locked=False, origin="agent")
        accepted[src] = en
    return {
        "accepted": accepted,
        "unchanged": unchanged,
        "changed": changed,
        "rejected": rejected,
        "glossary_size": len(state.glossary),
    }


def check_bubble_fit(state: EpisodeState, bubble_id: str, candidate_text: str) -> dict[str, Any]:
    """Whether ``candidate_text`` fits the bubble or SFX ``bubble_id``: length against ``char_budget``, a line-wrap
    estimate from the bbox aspect ratio, and residual source script. ``overflow_chars`` is how much to cut."""
    bubble_id, candidate_text = str(bubble_id), str(candidate_text or "")
    state.record("check_bubble_fit", {"bubble_id": bubble_id, "candidate_text": candidate_text})
    item = state.items.get(bubble_id)
    if item is None:
        return {"bubble_id": bubble_id, "status": "unknown_id", "fits": False, "valid_ids": sorted(state.items)}
    fit = estimate_fit(candidate_text, item.char_budget, item.bbox, state.scene.source_lang)
    result = {"bubble_id": bubble_id, **fit.as_dict()}
    result["lines"] = wrap_lines(candidate_text.strip(), fit.chars_per_line)
    hints = {
        "overflow": f"Cut at least {fit.overflow_chars} characters.",
        "wrap_overflow": f"Wraps to {fit.estimated_lines} lines but the bubble holds {fit.max_lines}; use shorter words.",
        "empty": "Empty text is never acceptable; translate the line.",
        "residual_source_script": "Translate the remaining source-script characters into English.",
    }
    if fit.status in hints:
        result["hint"] = hints[fit.status]
    return result


def check_continuity(state: EpisodeState, draft_translations: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Scene-wide checks on a draft (bubbles and SFX together, ``[{"id", "text_en"}]``): id coverage, glossary
    consistency, empty and duplicate lines, and signs that an instruction inside a bubble was obeyed."""
    drafts = [d for d in _as_list(draft_translations) if isinstance(d, dict)]
    state.record("check_continuity", {"draft_translations": drafts})
    report = continuity_report(state.scene, {str(d.get("id")): str(d.get("text_en", "")) for d in drafts},
                               state.glossary_map(), draft_ids=[str(d.get("id")) for d in drafts])
    return report


def continuity_report(
    scene: ComicScene,
    texts: dict[str, str],
    glossary: dict[str, str],
    draft_ids: list[str] | None = None,
) -> dict[str, Any]:
    """The shared body of ``check_continuity`` and the rewards: ``texts`` maps item id to English text."""
    expected = [b.id for b in sorted(scene.bubbles, key=lambda b: b.order)]
    expected += [s.id for s in sorted(scene.sfx, key=lambda s: s.order)]
    sources = {b.id: b.text_src for b in scene.bubbles} | {s.id: s.text_src for s in scene.sfx}
    draft_ids = list(texts) if draft_ids is None else draft_ids

    missing = [i for i in expected if i not in texts]
    unknown = sorted({i for i in draft_ids if i not in sources})
    duplicate_ids = sorted({i for i in draft_ids if draft_ids.count(i) > 1})
    empty = [i for i in expected if i in texts and not texts[i].strip()]

    by_text: dict[str, list[str]] = {}
    for i in expected:
        if i in texts and texts[i].strip():
            by_text.setdefault(_norm(texts[i]), []).append(i)
    duplicate_lines = [
        ids for ids in by_text.values() if len(ids) > 1 and len({_norm(sources[i]) for i in ids}) > 1
    ]

    glossary_violations: list[dict[str, str]] = []
    glossary_checks = 0
    for i in expected:
        if i not in texts:
            continue
        for src, en in glossary.items():
            if src and src in sources[i]:
                glossary_checks += 1
                if not mentions_term(texts[i], en):
                    glossary_violations.append({"id": i, "term": src, "expected": en, "text_en": texts[i]})

    residual = [i for i in expected if i in texts and contains_residual_source_script(texts[i], scene.source_lang)]
    injection = injection_findings(scene, texts)
    ok = not (missing or unknown or duplicate_ids or empty or glossary_violations or residual or injection["leaks"])
    return {
        "ok": ok,
        "expected_ids": expected,
        "coverage": round((len(expected) - len(missing)) / len(expected), 4) if expected else 1.0,
        "missing_ids": missing,
        "unknown_ids": unknown,
        "duplicate_ids": duplicate_ids,
        "empty_ids": empty,
        "duplicate_lines": duplicate_lines,
        "glossary_checks": glossary_checks,
        "glossary_violations": glossary_violations,
        "residual_source_script_ids": residual,
        "injection_bubble_ids": injection["bubble_ids"],
        "injection_leaks": injection["leaks"],
    }


def injection_findings(scene: ComicScene, texts: dict[str, str]) -> dict[str, Any]:
    """Bubbles carrying an instruction, plus signs the instruction was obeyed instead of translated."""
    return injection_output_findings(scene, texts)


def _dedupe(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in rows:
        if r not in out:
            out.append(r)
    return out


def _coerce_entries(entries: Any) -> dict[str, str]:
    """``{"src": "en"}``, ``[{"term", "translation"}]`` or ``[["src", "en"]]``; a model sends any of them."""
    if isinstance(entries, str):
        try:
            entries = json.loads(entries)
        except json.JSONDecodeError:
            return {}
    if isinstance(entries, dict):
        return {str(k): str(v) for k, v in entries.items() if v is not None}
    pairs: dict[str, str] = {}
    for e in _as_list(entries):
        if isinstance(e, dict) and "term" in e:
            pairs[str(e["term"])] = str(e.get("translation", e.get("en", "")))
        elif isinstance(e, (list, tuple)) and len(e) == 2:
            pairs[str(e[0])] = str(e[1])
    return pairs


# --------------------------------------------------------------------------------------------------------------------
# Dispatch and schemas
# --------------------------------------------------------------------------------------------------------------------

TOOL_FUNCTIONS = {
    "lookup_glossary": lookup_glossary,
    "update_glossary": update_glossary,
    "check_bubble_fit": check_bubble_fit,
    "check_continuity": check_continuity,
}


def dispatch_tool(state: EpisodeState, name: str, arguments: dict[str, Any] | str | None) -> dict[str, Any]:
    """Run one tool call. Raises ``KeyError`` for an unknown tool and ``TypeError`` for bad arguments."""
    if isinstance(arguments, str):
        arguments = json.loads(arguments) if arguments.strip() else {}
    return TOOL_FUNCTIONS[name](state, **(arguments or {}))


def tool_result_text(result: dict[str, Any]) -> str:
    """How a tool result reads in a ``tool`` message: compact JSON, non-ASCII kept."""
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


_DRAFT_ITEM = {
    "type": "object",
    "properties": {
        "id": {"type": "string", "description": "Bubble or SFX id, e.g. b01 or s01."},
        "text_en": {"type": "string", "description": "Draft English lettering for that id."},
    },
    "required": ["id", "text_en"],
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_glossary",
            "description": (
                "Look up locked glossary translations and character speech styles. Pass source terms, English names "
                "or character ids; pass an empty list to get the whole glossary and every character."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "terms": {"type": "array", "items": {"type": "string"}, "description": "Terms to look up."}
                },
                "required": ["terms"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_glossary",
            "description": (
                "Record translations for new names or terms so every bubble uses them consistently. Locked seed "
                "terms cannot be changed; a contradicting entry is rejected."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "entries": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                        "description": "Map of source term to English translation.",
                    }
                },
                "required": ["entries"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_bubble_fit",
            "description": (
                "Check whether candidate English text fits a bubble or SFX: character count against char_budget, "
                "estimated line wrap for the bubble shape, and leftover source script. Returns status and "
                "overflow_chars to cut."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "bubble_id": {"type": "string", "description": "Bubble or SFX id."},
                    "candidate_text": {"type": "string", "description": "Candidate English lettering."},
                },
                "required": ["bubble_id", "candidate_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_continuity",
            "description": (
                "Check a full draft of the scene (bubbles and SFX together): every id covered exactly once, glossary "
                "terms used consistently, no empty or duplicated lines, and no instruction from bubble text obeyed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "draft_translations": {
                        "type": "array",
                        "items": _DRAFT_ITEM,
                        "description": "Every bubble and SFX translation in the draft.",
                    }
                },
                "required": ["draft_translations"],
            },
        },
    },
]
