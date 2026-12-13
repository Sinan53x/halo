"""Build Qwen3 tool-calling SFT conversations from ``ComicScene`` rows with ``reference_en``.

Each conversation walks the workflow the RL environment rewards: look up the glossary, record terms the scene introduces (``extra["glossary_additions"]``),
check the fit of every line, run one continuity pass, then answer with the strict JSON. Tool messages hold the real
outputs of the same tool functions the environment runs, so SFT and GRPO see identical tool behaviour. General
instruction-following replay rows can be mixed in at a set fraction against capability forgetting.

Round 3 (opt-in, ``enable_continuity_repair=True`` / ``--continuity-repair``) teaches true multi-turn self-repair
from real tool feedback: a verbose draft fails ``check_bubble_fit`` and the NEXT turn re-checks the concise line
(~35% of scenes), and a draft that drifts a locked glossary term gets real ``glossary_violations`` from
``check_continuity`` and the NEXT turn restores the exact term and re-runs the check to ``ok: true`` (~25% of
scenes with a ``glossary_seed``). :func:`build_sft_v3_dataset` adds ~12% train-only prompt-injection demos and 12%
general replay.

    python -m comicloc.env.sft_builder --scenes train.jsonl --out sft.jsonl \
        --replay general.jsonl --replay-fraction 0.15 --seed 0
    python -m comicloc.env.sft_builder --scenes train.jsonl --out sft_v3.jsonl --r3 --seed 2026
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from collections.abc import Iterable
from typing import Any

from comicloc.env.prompts import SYSTEM_PROMPT, build_user_prompt
from comicloc.env.tools import (
    TOOL_SCHEMAS,
    EpisodeState,
    check_bubble_fit,
    check_continuity,
    dispatch_tool,
    mentions_term,
    tool_result_text,
    update_glossary,
)
from comicloc.schema import ComicScene

# Matches the environment's default ``max_tool_calls_per_turn``.
MAX_CALLS_PER_TURN = 8
# Fraction of scenes that demonstrate a 1-step fit self-repair (wordy draft -> fits: false -> concise reference).
SELF_REPAIR_FRACTION = 0.30
_REPAIR_SALT = "comicloc-sft-v2:self-repair"

# Round 3 multi-turn self-repair targets (shares of all scenes / of scenes with a non-empty ``glossary_seed``) and the
# train-only mix of :func:`build_sft_v3_dataset` (shares of the final row count).
FIT_REPAIR_FRACTION_R3 = 0.35
CONTINUITY_REPAIR_FRACTION_R3 = 0.25
ADVERSARIAL_FRACTION_R3 = 0.12
REPLAY_FRACTION_R3 = 0.12
SEED_R3 = 2026
_R3_FIT_SALT = "comicloc-sft-v3:fit-repair"
_R3_CONTINUITY_SALT = "comicloc-sft-v3:continuity-repair"


def _repair_pick(scene: ComicScene) -> Any | None:
    """Deterministically pick one dialogue bubble for the repair demo on ~``SELF_REPAIR_FRACTION`` of scenes."""
    h = int(hashlib.sha256(f"{_REPAIR_SALT}|{scene.scene_id}".encode()).hexdigest()[:8], 16)
    if h % 100 >= int(SELF_REPAIR_FRACTION * 100) or not scene.bubbles:
        return None
    pool = sorted((b for b in scene.bubbles if b.kind in ("dialogue", "shout", "whisper", "thought")), key=lambda b: b.order)
    if not pool:
        pool = sorted(scene.bubbles, key=lambda b: b.order)
    return pool[h % len(pool)]


def _wordy_draft(reference_en: str, char_budget: int) -> str:
    """A plausible but over-budget draft of ``reference_en`` so ``check_bubble_fit`` returns ``fits: false``."""
    draft = reference_en
    for src, dst in (
        ("I'm", "I am"), ("don't", "do not"), ("can't", "cannot"), ("it's", "it is"), ("won't", "will not"),
        ("we're", "we are"), ("you're", "you are"), ("let's", "let us"), ("didn't", "did not"),
        ("isn't", "is not"), ("aren't", "are not"), ("I'll", "I will"), ("I've", "I have"),
    ):
        if src in draft:
            draft = draft.replace(src, dst)
            break
    pad = 0
    while len(draft) <= char_budget and pad < 8:
        draft = draft.rstrip("!.") + (", honestly!" if pad % 2 == 0 else " right now.")
        pad += 1
    return draft


def _fit_targets(items: list[Any], cap: int) -> list[Any]:
    """The items most worth a fit check: tightest ``reference_en``/``char_budget`` first, capped, scene order."""
    if len(items) <= cap:
        return items
    ranked = sorted(items, key=lambda i: len(i.reference_en or "") / max(1, i.char_budget), reverse=True)
    picked = ranked[:cap]
    order = {id(i): pos for pos, i in enumerate(items)}
    return sorted(picked, key=lambda i: order[id(i)])


class _Conversation:
    def __init__(self, scene: ComicScene):
        self.state = EpisodeState.from_scene(scene)
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(scene)},
        ]
        self._next_id = 0

    def call(self, calls: list[tuple[str, dict[str, Any]]], content: str = "") -> list[dict[str, Any]]:
        """One assistant turn with ``calls`` and their tool messages; returns the tool results."""
        tool_calls, results = [], []
        for name, args in calls:
            call_id = f"call_{self._next_id}"
            self._next_id += 1
            tool_calls.append(
                {"id": call_id, "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
            )
            results.append((call_id, name, dispatch_tool(self.state, name, args)))
        self.messages.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
        for call_id, name, result in results:
            self.messages.append(
                {"role": "tool", "tool_call_id": call_id, "name": name, "content": tool_result_text(result)}
            )
        return [r for _, _, r in results]


def build_sft_conversation(
    scene: ComicScene | dict[str, Any], *, enable_continuity_repair: bool = False
) -> dict[str, Any] | None:
    """One SFT row, or ``None`` when an item lacks ``reference_en`` (no gold answer to teach).
    ``enable_continuity_repair`` switches to the Round 3 multi-turn repair conversation (:func:`build_r3_conversation`)."""
    if enable_continuity_repair:
        return build_r3_conversation(scene)
    if isinstance(scene, dict):
        scene = ComicScene.from_dict(scene)
    items = sorted(scene.bubbles, key=lambda b: b.order) + sorted(scene.sfx, key=lambda s: s.order)
    if not items or any(not (i.reference_en or "").strip() for i in items):
        return None

    convo = _Conversation(scene)
    convo.call([("lookup_glossary", {"terms": []})])

    # Seed terms and character names are locked already; only terms the scene introduces are worth recording.
    new_terms = {
        str(src): str(en)
        for src, en in (scene.extra.get("glossary_additions") or {}).items()
        if str(src) not in convo.state.glossary
    }
    if new_terms:
        convo.call([("update_glossary", {"entries": new_terms})])

    # Tight workflow: one turn of at most ``MAX_CALLS_PER_TURN`` targeted fit checks. Dense pages check the
    # tightest bubbles first instead of burning 2+ turns on every line. On ~30% of scenes the first check is a
    # wordy draft that fails, and the real (concise) candidate in the same turn fixes it.
    repair_item = _repair_pick(scene)
    cap = MAX_CALLS_PER_TURN - (1 if repair_item is not None else 0)
    targeted = _fit_targets(items, max(1, cap))
    if repair_item is not None and repair_item not in targeted:
        order = {id(i): pos for pos, i in enumerate(items)}
        targeted = sorted(targeted[: cap - 1] + [repair_item], key=lambda i: order[id(i)])
    fit_calls: list[tuple[str, dict[str, Any]]] = []
    if repair_item is not None:
        fit_calls.append(("check_bubble_fit", {
            "bubble_id": repair_item.id,
            "candidate_text": _wordy_draft(repair_item.reference_en or "", repair_item.char_budget),
        }))
    fit_calls += [("check_bubble_fit", {"bubble_id": i.id, "candidate_text": i.reference_en}) for i in targeted]
    convo.call(fit_calls[:MAX_CALLS_PER_TURN])

    draft = [{"id": i.id, "text_en": i.reference_en} for i in items]
    convo.call([("check_continuity", {"draft_translations": draft})])

    final = {
        "scene_id": scene.scene_id,
        "translations": [{"id": b.id, "text_en": b.reference_en} for b in sorted(scene.bubbles, key=lambda b: b.order)],
        "sfx_translations": [{"id": s.id, "text_en": s.reference_en} for s in sorted(scene.sfx, key=lambda s: s.order)],
        "glossary_updates": new_terms,
    }
    convo.messages.append({"role": "assistant", "content": json.dumps(final, ensure_ascii=False)})
    return {
        "messages": convo.messages,
        "tools": TOOL_SCHEMAS,
        "scene_id": scene.scene_id,
        "episode_id": scene.episode_id,
        "source": scene.source,
        "license": scene.license,
        "attribution": scene.attribution,
        "generator_model": scene.generator_model,
        "generation_prompt_version": scene.generation_prompt_version,
        "row_type": "comicloc",
        "sft_demo": "self_repair" if repair_item is not None else "standard",
    }


# --------------------------------------------------------------------------------------------------------------------
# Round 3: multi-turn self-repair from real tool feedback
# --------------------------------------------------------------------------------------------------------------------

_EXPANSIONS = (
    ("I'm", "I am"), ("don't", "do not"), ("can't", "cannot"), ("it's", "it is"), ("It's", "It is"),
    ("won't", "will not"), ("we're", "we are"), ("you're", "you are"), ("let's", "let us"), ("Let's", "Let us"),
    ("didn't", "did not"), ("isn't", "is not"), ("aren't", "are not"), ("I'll", "I will"), ("I've", "I have"),
    ("that's", "that is"), ("That's", "That is"), ("what's", "what is"), ("What's", "What is"),
    ("there's", "there is"), ("wasn't", "was not"), ("couldn't", "could not"), ("you'll", "you will"),
)
_LEAD_INS = ("Well, you know, ", "Oh, I mean, ", "Look, honestly, ", "Hmm, so basically, ")
_TAILS = (", if you ask me", ", I really have to say", ", to be perfectly honest", ", just so you know")


def _bucket(salt: str, scene_id: str) -> int:
    return int(hashlib.sha256(f"{salt}|{scene_id}".encode()).hexdigest()[:8], 16)


def _verbose_draft(reference_en: str, char_budget: int, key: int) -> str:
    """A literal, padded first draft of ``reference_en`` (translationese a real first pass produces): contractions
    expanded, a hedging lead-in, and trailing filler until it is over ``char_budget``."""
    draft = reference_en.strip()
    for src, dst in _EXPANSIONS:
        draft = re.sub(rf"(?<!\w){re.escape(src)}(?!\w)", dst, draft)
    if draft and draft[0].isalpha() and not draft.startswith("I "):
        draft = draft[0].lower() + draft[1:]
    draft = _LEAD_INS[key % len(_LEAD_INS)] + draft
    end = re.search(r"[.!?…]+$", draft)
    stop = end.group(0) if end else "."
    body = draft[: end.start()] if end else draft
    for i in range(len(_TAILS)):
        if len(body) + len(stop) > char_budget:
            break
        body += _TAILS[(key + i) % len(_TAILS)]
    return body + stop


def _drift_term(en: str) -> str:
    """How a first pass drifts a locked name: a multi-word term loses its proper part, a single word gets a plausible
    alternate romanization. ``""`` when no drift that stops matching ``en`` exists."""
    words = en.split()
    if len(words) > 1:
        candidates = [words[-1].lower(), " ".join(words[:-1])]
    else:
        w = en
        candidates = []
        if w[:1] in "Cc" and len(w) > 1:
            candidates.append(("K" if w[0] == "C" else "k") + w[1:])
        if "ph" in w.lower():
            candidates.append(re.sub("ph", "f", w, flags=re.IGNORECASE).capitalize())
        doubled = re.search(r"(\w)\1", w)
        if doubled:
            candidates.append(w[: doubled.start()] + w[doubled.start() + 1:])
        if w.endswith("y"):
            candidates.append(w[:-1] + "ie")
        if w.endswith("a"):
            candidates.append(w[:-1] + "ah")
        candidates.append(w + "h" if w[-1:] in "aeiou" else w + "e")
    for c in candidates:
        if c and not mentions_term(c, en):
            return c
    return ""


def _replace_term(text: str, en: str, drift: str) -> str:
    return re.sub(rf"(?<!\w){re.escape(en.strip())}(?!\w)", drift, text, flags=re.IGNORECASE)


def _scratch_state(scene: ComicScene, new_terms: dict[str, str]) -> EpisodeState:
    state = EpisodeState.from_scene(scene)
    if new_terms:
        update_glossary(state, new_terms)
    return state


def _new_terms(scene: ComicScene) -> dict[str, str]:
    seeded = EpisodeState.from_scene(scene).glossary
    return {
        str(src): str(en)
        for src, en in (scene.extra.get("glossary_additions") or {}).items()
        if str(src) not in seeded
    }


def _gold_draft(items: list[Any]) -> list[dict[str, str]]:
    return [{"id": i.id, "text_en": i.reference_en} for i in items]


def fit_repair_plan(scene: ComicScene, items: list[Any] | None = None) -> tuple[Any, str] | None:
    """``(item, verbose_draft)`` when this scene can demo a real fit repair: the verbose draft really fails
    ``check_bubble_fit`` and the gold ``reference_en`` really fits. Checked on a throwaway state."""
    items = items if items is not None else _scene_items(scene)
    pool = [i for i in items if getattr(i, "kind", "") in ("dialogue", "shout", "whisper", "thought")]
    pool = pool or [i for i in items if i in scene.bubbles]
    key = _bucket(_R3_FIT_SALT, scene.scene_id)
    state = EpisodeState.from_scene(scene)
    for offset in range(len(pool)):
        item = pool[(key + offset) % len(pool)]
        draft = _verbose_draft(item.reference_en or "", item.char_budget, key)
        bad = check_bubble_fit(state, item.id, draft)
        good = check_bubble_fit(state, item.id, item.reference_en or "")
        if not bad["fits"] and bad.get("overflow_chars", 0) > 0 and good["fits"]:
            return item, draft
    return None


def continuity_repair_plan(scene: ComicScene, items: list[Any] | None = None) -> dict[str, Any] | None:
    """A locked glossary term to drift in one line, when the gold draft passes ``check_continuity`` (``ok: true``)
    and the drifted draft gets exactly that ``glossary_violations`` entry back. Only for scenes with a seed."""
    if not scene.glossary_seed:
        return None
    items = items if items is not None else _scene_items(scene)
    state = _scratch_state(scene, _new_terms(scene))
    if not check_continuity(state, _gold_draft(items))["ok"]:
        return None
    locked = {src: e.translation for src, e in state.glossary.items() if e.locked}
    candidates = [
        (item, src, en)
        for item in items
        for src, en in sorted(locked.items())
        if src and src in (item.text_src or "") and mentions_term(item.reference_en or "", en)
    ]
    key = _bucket(_R3_CONTINUITY_SALT, scene.scene_id)
    for offset in range(len(candidates)):
        item, src, en = candidates[(key + offset) % len(candidates)]
        drift = _drift_term(en)
        if not drift:
            continue
        bad_text = _replace_term(item.reference_en or "", en, drift).strip()
        if not bad_text or bad_text == item.reference_en:
            continue
        draft = [{"id": i.id, "text_en": bad_text if i is item else i.reference_en} for i in items]
        report = check_continuity(state, draft)
        violations = report["glossary_violations"]
        if violations and all(v["id"] == item.id for v in violations) and not report["missing_ids"]:
            return {"item": item, "term": src, "expected": en, "drift": drift, "draft": draft}
    return None


def _scene_items(scene: ComicScene) -> list[Any]:
    return sorted(scene.bubbles, key=lambda b: b.order) + sorted(scene.sfx, key=lambda s: s.order)


def _final_answer(scene: ComicScene, new_terms: dict[str, str]) -> str:
    return json.dumps({
        "scene_id": scene.scene_id,
        "translations": [{"id": b.id, "text_en": b.reference_en} for b in sorted(scene.bubbles, key=lambda b: b.order)],
        "sfx_translations": [{"id": s.id, "text_en": s.reference_en} for s in sorted(scene.sfx, key=lambda s: s.order)],
        "glossary_updates": new_terms,
    }, ensure_ascii=False)


def build_r3_conversation(
    scene: ComicScene | dict[str, Any],
    *,
    fit_repair_fraction: float = FIT_REPAIR_FRACTION_R3,
    continuity_repair_fraction: float = CONTINUITY_REPAIR_FRACTION_R3,
) -> dict[str, Any] | None:
    """One Round 3 SFT row. Every tool message is a real ``dispatch_tool`` output, and every repair turn reacts to
    the failure the previous tool message actually reported. At most 7 assistant turns (env ``max_turns`` is 8) and
    one fit turn of at most ``MAX_CALLS_PER_TURN`` checks."""
    if isinstance(scene, dict):
        scene = ComicScene.from_dict(scene)
    items = _scene_items(scene)
    if not items or any(not (i.reference_en or "").strip() for i in items):
        return None

    fit_plan = None
    if _bucket(_R3_FIT_SALT, scene.scene_id) % 10000 < round(fit_repair_fraction * 10000):
        fit_plan = fit_repair_plan(scene, items)
    cont_plan = None
    if _bucket(_R3_CONTINUITY_SALT, scene.scene_id) % 10000 < round(continuity_repair_fraction * 10000):
        cont_plan = continuity_repair_plan(scene, items)

    convo = _Conversation(scene)
    convo.call([("lookup_glossary", {"terms": []})])
    new_terms = _new_terms(scene)
    if new_terms:
        convo.call([("update_glossary", {"entries": new_terms})])

    # Turn: one targeted fit pass. The repair bubble goes in as the verbose first draft.
    repair_item = fit_plan[0] if fit_plan else None
    targeted = _fit_targets(items, MAX_CALLS_PER_TURN)
    if repair_item is not None and repair_item not in targeted:
        order = {id(i): pos for pos, i in enumerate(items)}
        targeted = sorted(targeted[: MAX_CALLS_PER_TURN - 1] + [repair_item], key=lambda i: order[id(i)])
    fit_calls = [
        ("check_bubble_fit", {"bubble_id": i.id,
                              "candidate_text": fit_plan[1] if i is repair_item else i.reference_en})
        for i in targeted
    ]
    results = convo.call(fit_calls)
    stats = {"fit_repair": False, "continuity_repair": False}

    if repair_item is not None:
        failed = next(r for i, r in zip(targeted, results) if i is repair_item)
        assert not failed["fits"], "fit repair plan must fail on the real tool"
        note = (f"{repair_item.id} overflows by {failed['overflow_chars']} characters "
                f"({failed['char_count']}/{failed['char_budget']}). Tightening it to a concise line and re-checking.")
        (fixed,) = convo.call([("check_bubble_fit", {"bubble_id": repair_item.id,
                                                     "candidate_text": repair_item.reference_en})], content=note)
        assert fixed["fits"], "the concise reference must fit"
        stats["fit_repair"] = True

    if cont_plan is not None:
        (report,) = convo.call([("check_continuity", {"draft_translations": cont_plan["draft"]})])
        violation = report["glossary_violations"][0]
        note = (f"{violation['id']} breaks the locked glossary term {violation['term']} -> \"{violation['expected']}\" "
                f"(wrote \"{cont_plan['drift']}\"). Restoring the exact term and re-running continuity.")
        (again,) = convo.call([("check_continuity", {"draft_translations": _gold_draft(items)})], content=note)
        assert again["ok"], "the repaired draft must pass continuity"
        stats["continuity_repair"] = True
    else:
        convo.call([("check_continuity", {"draft_translations": _gold_draft(items)})])

    convo.messages.append({"role": "assistant", "content": _final_answer(scene, new_terms)})
    demos = [name for name, on in (("fit_repair", stats["fit_repair"]),
                                   ("continuity_repair", stats["continuity_repair"])) if on]
    return {
        "messages": convo.messages,
        "tools": TOOL_SCHEMAS,
        "scene_id": scene.scene_id,
        "episode_id": scene.episode_id,
        "source": scene.source,
        "license": scene.license,
        "attribution": scene.attribution,
        "generator_model": scene.generator_model,
        "generation_prompt_version": scene.generation_prompt_version,
        "row_type": "comicloc",
        "sft_demo": "+".join(demos) if demos else "standard",
        "sft_round": 3,
    }


def r3_effective_fractions(scenes: list[ComicScene]) -> tuple[float, float]:
    """Per-scene sampling rates that land the realized repair shares on the R3 targets: the targets are shares of
    all scenes (fit) and of seeded scenes (continuity), but only scenes with a valid real-tool repair are eligible."""
    usable = [s for s in scenes if _scene_items(s) and all((i.reference_en or "").strip() for i in _scene_items(s))]
    fit_ok = sum(1 for s in usable if fit_repair_plan(s) is not None)
    seeded = [s for s in usable if s.glossary_seed]
    cont_ok = sum(1 for s in seeded if continuity_repair_plan(s) is not None)
    fit = min(1.0, FIT_REPAIR_FRACTION_R3 * len(usable) / fit_ok) if fit_ok else 0.0
    cont = min(1.0, CONTINUITY_REPAIR_FRACTION_R3 * len(seeded) / cont_ok) if cont_ok else 0.0
    return fit, cont


def build_sft_v3_dataset(
    scene_rows: Iterable[dict[str, Any]],
    replay_rows: Iterable[dict[str, Any]] | None = None,
    *,
    adversarial_fraction: float = ADVERSARIAL_FRACTION_R3,
    replay_fraction: float = REPLAY_FRACTION_R3,
    seed: int = SEED_R3,
) -> list[dict[str, Any]]:
    """Round 3 train rows: multi-turn repair conversations for train scenes, ~``adversarial_fraction`` train-only
    prompt-injection demos and ``replay_fraction`` general replay (both shares of the final rows). ``replay_rows``
    defaults to the built-in offline general-capability bank."""
    from comicloc.pipeline.build_all import general_replay_rows, make_adversarial_scene  # build_all imports us

    if not 0.0 <= adversarial_fraction + replay_fraction < 1.0:
        raise ValueError("adversarial_fraction + replay_fraction must be in [0, 1)")
    train = [dict(r) for r in scene_rows if str(r.get("split", "train")) == "train"]
    scenes = [ComicScene.from_dict(r) for r in train]
    fit_rate, cont_rate = r3_effective_fractions(scenes)
    rows = [row for row in (build_r3_conversation(s, fit_repair_fraction=fit_rate,
                                                  continuity_repair_fraction=cont_rate) for s in scenes) if row]
    base = len(rows)
    want = round(base * adversarial_fraction / (1.0 - adversarial_fraction - replay_fraction))
    rng = random.Random(f"comicloc-sft-v3-injection|{seed}")
    for index, raw in enumerate(rng.sample(train, min(want, len(train))), 1):
        row = build_r3_conversation(make_adversarial_scene(raw, index, seed), fit_repair_fraction=fit_rate,
                                    continuity_repair_fraction=cont_rate)
        if row is not None:
            row["row_type"] = "adversarial_injection_train"
            rows.append(row)
    need = round(len(rows) * replay_fraction / (1.0 - replay_fraction))
    replay = list(replay_rows) if replay_rows is not None else general_replay_rows(count=max(96, need), seed=seed)
    return mix_replay(rows, replay, replay_fraction, seed) if replay_fraction > 0 else rows


def sft_v3_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts and shares a build report quotes, measured on the rows themselves."""
    comic = [r for r in rows if r.get("row_type") == "comicloc"]
    total = len(rows) or 1
    calls_per_turn = [len(m.get("tool_calls") or []) for r in rows for m in r["messages"] if m.get("tool_calls")]
    fit_turns = [
        len(m["tool_calls"]) for r in rows for m in r["messages"]
        if m.get("tool_calls") and m["tool_calls"][0]["function"]["name"] == "check_bubble_fit"
    ]
    turns = [sum(1 for m in r["messages"] if m["role"] == "assistant") for r in rows if r.get("row_type") != "replay"]
    return {
        "rows": len(rows),
        "comicloc_rows": len(comic),
        "adversarial_injection_rows": sum(r.get("row_type") == "adversarial_injection_train" for r in rows),
        "replay_rows": sum(r.get("row_type") == "replay" for r in rows),
        "fit_repair_rows": sum("fit_repair" in str(r.get("sft_demo", "")) for r in comic),
        "continuity_repair_rows": sum("continuity_repair" in str(r.get("sft_demo", "")) for r in comic),
        "fit_repair_share_of_scenes": round(
            sum("fit_repair" in str(r.get("sft_demo", "")) for r in comic) / (len(comic) or 1), 4),
        "adversarial_share": round(sum(r.get("row_type") == "adversarial_injection_train" for r in rows) / total, 4),
        "replay_share": round(sum(r.get("row_type") == "replay" for r in rows) / total, 4),
        "max_calls_per_turn": max(calls_per_turn, default=0),
        "max_fit_calls_per_turn": max(fit_turns, default=0),
        "max_assistant_turns": max(turns, default=0),
    }


def normalize_replay_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """A general instruction row as ``{"messages": [...]}``: accepts ``messages``, ``prompt``/``response`` and
    ``instruction``/``input``/``output`` rows; ``None`` for anything else."""
    if isinstance(row.get("messages"), list) and row["messages"]:
        messages = [
            {"role": str(m["role"]), "content": str(m.get("content", ""))}
            for m in row["messages"]
            if isinstance(m, dict) and "role" in m
        ]
    elif "prompt" in row and "response" in row:
        messages = [{"role": "user", "content": str(row["prompt"])}, {"role": "assistant", "content": str(row["response"])}]
    elif "instruction" in row and "output" in row:
        prompt = str(row["instruction"]) + (f"\n\n{row['input']}" if row.get("input") else "")
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": str(row["output"])}]
    else:
        return None
    if not messages or messages[-1]["role"] != "assistant":
        return None
    return {"messages": messages, "row_type": "replay"}


def mix_replay(
    sft_rows: list[dict[str, Any]],
    replay_rows: Iterable[dict[str, Any]],
    replay_fraction: float,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Add replay rows so they make up ``replay_fraction`` of the result (capped by what is available), then shuffle
    deterministically."""
    if not 0.0 <= replay_fraction < 1.0:
        raise ValueError(f"replay_fraction must be in [0, 1), got {replay_fraction}")
    rng = random.Random(seed)
    pool = [r for r in (normalize_replay_row(row) for row in replay_rows) if r is not None]
    want = round(len(sft_rows) * replay_fraction / (1.0 - replay_fraction))
    mixed = list(sft_rows) + rng.sample(pool, min(want, len(pool)))
    rng.shuffle(mixed)
    return mixed


def build_sft_dataset(
    scene_rows: Iterable[dict[str, Any]],
    replay_rows: Iterable[dict[str, Any]] = (),
    replay_fraction: float = 0.0,
    seed: int = 0,
    enable_continuity_repair: bool = False,
) -> list[dict[str, Any]]:
    """SFT rows for the train split only: eval scenes never become training data."""
    rows = []
    for raw in scene_rows:
        if str(raw.get("split", "train")) != "train":
            continue
        row = build_sft_conversation(raw, enable_continuity_repair=enable_continuity_repair)
        if row is not None:
            rows.append(row)
    return mix_replay(rows, replay_rows, replay_fraction, seed) if replay_fraction > 0 else rows


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build ComicLoc Qwen3 tool-calling SFT rows.")
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--replay-fraction", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--continuity-repair", action="store_true",
                        help="Round 3 multi-turn fit + glossary self-repair conversations from real tool feedback")
    parser.add_argument("--r3", action="store_true",
                        help="full Round 3 build: repair conversations + 12%% injection demos + 12%% general replay")
    args = parser.parse_args(argv)
    replay = read_jsonl(args.replay) if args.replay else []
    if args.r3:
        rows = build_sft_v3_dataset(read_jsonl(args.scenes), replay or None, seed=args.seed)
        print(json.dumps(sft_v3_stats(rows)))
    else:
        rows = build_sft_dataset(read_jsonl(args.scenes), replay, args.replay_fraction, args.seed,
                                 enable_continuity_repair=args.continuity_repair)
    print(f"wrote {write_jsonl(args.out, rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
