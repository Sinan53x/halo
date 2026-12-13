"""Round 5: Sonnet-5.5 Teacher-vs-Student + Firecrawl/Tavily SFX Lexicon + White Circle v2 DPO builder.

Directly targets the exact failure modes diagnosed in Round 4 error forensics:
  1. `sonnet_teacher_vs_student`: Claude Sonnet 5.5 (anthropic/claude-sonnet-5.5) winning multi-turn
     trajectories (WC-v2 clean) paired against our 4B Champion's real mistakes on the exact same train page.
  2. `gold_sfx_rescue`: Pepper&Carrot train pages with SFX where our 4B model tripped
     `inadequate_or_constant_filler_translation` or scored < 0.50 SFX coverage, paired with the human
     reference 4-turn tool conversation (`build_sft_conversation`) as chosen vs 4B's actual failed rollout.
  3. `lexicon_sfx_drill`: Compact KR/CN/JA comic SFX training scenes grounded directly in our 389-entry
     Tavily + Firecrawl lexicon (`data/knowledge/sfx_and_register_lexicon.json`), pairing authentic English
     comic SFX (chosen) against constant-filler SFX guesses like "Fzzz" / "Fwoosh" / "Tap" (rejected).
  4. `whitecircle_policy`: Pure live White Circle v2 PASS vs FLAGGED on-policy pairs.
  5. `prose_and_fit_margin`: High-prose / high-fit / high-SFX WC-PASS on-policy winners vs worse 4B rollouts.

Every scene (including synthetic lexicon drills) is verified for 0% contamination against the frozen
`eval.jsonl` (f3249dc8) and `fresh_eval.jsonl` (53b4ab08) before writing or privately pushing to HF.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from comicloc.env.sft_builder import build_sft_conversation
from comicloc.env.tools import TOOL_SCHEMAS
from comicloc.pipeline.build_all import _hf_card_header, write_json, write_jsonl
from comicloc.pipeline.distill_r4 import (
    DEFAULT_NAMESPACE,
    EVAL_PATH,
    FRESH_EVAL_PATH,
    PC_DIR,
    R3_DIR,
    Rollout,
    _episode_scores,
    contamination_gate,
    load_env_secrets,
    load_inputs,
    passes_gate,
    push_private,
    select_synthetic,
)
from comicloc.pipeline.dpo_r4 import _split_prompt_completion, _valid_dpo_rollout
from comicloc.pipeline.rest_em import (
    DEFAULT_SYNTH_TOTAL,
    REST_EM_CACHE_ROOT,
    REST_EM_GATE,
    WCCache,
    _run_live_wc_checks,
    load_rollouts_jsonl,
    rollout_cache_key,
    rollout_final_text,
    verify_frozen_benchmarks,
)
from comicloc.schema import Bubble, ComicScene, SFXItem

LEXICON_PATH = Path("data/knowledge/sfx_and_register_lexicon.json")
R5_MANIFEST_DIR = Path("data/built-r5")
SONNET_CACHE_PATH = Path.home() / ".cache" / "comicloc" / "r5_sonnet_teacher" / "rollouts.jsonl"

# Clean short comic SFX variants from the lexicon (skip long explanatory glosses like "sound of a door opening")
_DESC_WORDS = re.compile(
    r"\b(?:sound|noise|used|when|someone|something|action|feeling|also|like|from|the|of|a|an|for|in|to|being|very)\b",
    re.IGNORECASE,
)

# Short, punchy scene templates per language (zero overlap with Pepper&Carrot / fresh_eval)
_DRILL_TEMPLATES: dict[str, list[tuple[str, str, str, str]]] = {
    "ko": [
        ("잠깐, 저 소리 들렸어?", "Wait, did you hear that?", "어디서 나는 소리지?", "Where is it coming from?"),
        ("조심해! 뭔가 다가오고 있어!", "Watch out! Something's coming!", "꽉 잡아!", "Hold on tight!"),
        ("드디어 열렸다!", "It finally opened!", "안쪽을 확인해 보자.", "Let's check inside."),
        ("바람이 갑자기 거세졌어.", "The wind just picked up.", "지붕 위로 올라가자!", "Up to the roof!"),
        ("지금이야, 뛰어!", "Now—jump!", "늦으면 안 돼!", "Don't fall behind!"),
        ("가만히 있어 봐.", "Hold still a second.", "저기 풀숲이 움직였어.", "The bushes moved over there."),
    ],
    "zh": [
        ("等等，你听见那个声音了吗？", "Wait, did you hear that?", "从屋顶传来的！", "It came from the roof!"),
        ("小心！快闪开！", "Watch out! Move!", "好险，差点就中招了。", "Close call—nearly got hit."),
        ("门开了，我们进去吧。", "The door's open—let's go in.", "别发出声音。", "Keep quiet."),
        ("起风了，抓紧缆绳！", "Wind's picking up—grab the rope!", "我抓稳了！", "Got it!"),
        ("就在前面，快追！", "Right ahead—chase them!", "别让他们跑了！", "Don't let them get away!"),
        ("嘘，先别动。", "Shh, don't move.", "草丛里有动静。", "Something moved in the grass."),
    ],
    "ja": [
        ("待って、今の音聞こえた？", "Wait, did you hear that?", "屋根の上から聞こえたよ！", "It came from the roof!"),
        ("危ない！伏せて！", "Watch out! Get down!", "ぎりぎり間に合った…", "Just barely made it..."),
        ("やっと開いたぞ！", "It's finally open!", "中を確かめよう。", "Let's check inside."),
        ("急に風が強くなってきた。", "The wind picked up fast.", "しっかり掴まって！", "Hold on tight!"),
        ("今だ、飛び越えろ！", "Now—leap across!", "遅れるなよ！", "Don't fall behind!"),
        ("静かに、動くな。", "Quiet—don't move.", "茂みが揺れたぞ。", "The bushes just shook."),
    ],
}

_FILLER_BAD_SFX = ("Fzzz", "Fwoosh!", "Tap", "Bang!", "Shhh")


def _pick_clean_sfx_en(entry: dict[str, Any]) -> str | None:
    """Extract a punchy 1-3 word comic SFX string from a lexicon entry, or None if only prose glosses exist."""
    for v in entry.get("en_variants") or []:
        s = str(v).strip().strip(".,;\"'")
        if not s or len(s) > 18 or len(s.split()) > 2:
            continue
        if _DESC_WORDS.search(s):
            continue
        if not re.search(r"[A-Za-z]{2,}", s):
            continue
        return s.upper()
    return None


def build_lexicon_sfx_drills(
    lexicon_path: Path = LEXICON_PATH,
    *,
    per_lang: int = 25,
    seed: int = 505,
) -> list[tuple[ComicScene, list[dict[str, Any]], list[dict[str, Any]]]]:
    """Create compact KR/CN/JA SFX drill scenes from the Firecrawl/Tavily lexicon with chosen & filler-rejected pairs.

    Returns list of `(scene, chosen_messages, rejected_messages)` where `chosen_messages` is a real 4-turn
    tool-calling trace with authentic lexicon SFX and `rejected_messages` replaces SFX with constant filler
    ("Fzzz" / "Fwoosh!" / "Tap") — the exact error responsible for 49/51 held-out failures.
    """
    if not lexicon_path.is_file():
        return []
    lex = json.loads(lexicon_path.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    drills: list[tuple[ComicScene, list[dict[str, Any]], list[dict[str, Any]]]] = []

    for lang in ("ko", "zh", "ja"):
        entries = []
        for e in lex.get("sfx_lexicon", {}).get(lang, []):
            src = str(e.get("src") or "").strip()
            en = _pick_clean_sfx_en(e)
            if src and en:
                entries.append((src, en))
        rng.shuffle(entries)
        templates = _DRILL_TEMPLATES[lang]

        idx = 0
        made = 0
        while made < per_lang and idx + 4 <= len(entries):
            chunk = entries[idx : idx + 4]
            idx += 4
            b1_src, b1_en, b2_src, b2_en = templates[made % len(templates)]
            sid = f"r5_lex_sfx_{lang}_{made:03d}"
            ep_id = f"r5_lex_sfx_ep_{lang}_{made // 5:02d}"
            bubbles = [
                Bubble(
                    id="b01",
                    order=1,
                    kind="dialogue",
                    text_src=b1_src,
                    char_budget=max(24, len(b1_en) + 12),
                    reference_en=b1_en,
                ),
                Bubble(
                    id="b02",
                    order=2,
                    kind="dialogue",
                    text_src=b2_src,
                    char_budget=max(24, len(b2_en) + 12),
                    reference_en=b2_en,
                ),
            ]
            sfx_units = [
                SFXItem(
                    id=f"s{k + 1:02d}",
                    order=k + 1,
                    text_src=src,
                    char_budget=max(12, len(en) + 8),
                    reference_en=en,
                )
                for k, (src, en) in enumerate(chunk)
            ]
            scene = ComicScene(
                scene_id=sid,
                episode_id=ep_id,
                page_num=(made % 5) + 1,
                source="firecrawl_tavily_lexicon_r5",
                license="Apache-2.0",
                attribution="ComicLoc-Agent Firecrawl/Tavily SFX Lexicon (factual comic onomatopoeia entries)",
                split="train",
                source_lang=lang,
                target_lang="en",
                bubbles=bubbles,
                sfx=sfx_units,
                glossary_seed={},
                characters=[],
            )
            row = build_sft_conversation(scene)
            if not row or not row.get("messages"):
                continue
            chosen_msgs = list(row["messages"])
            # Construct realistic rejected completion: exact same tool loop, but constant filler SFX in final JSON
            filler = _FILLER_BAD_SFX[(made + len(drills)) % len(_FILLER_BAD_SFX)]
            rej_msgs = [dict(m) for m in chosen_msgs]
            final_obj = json.loads(str(rej_msgs[-1]["content"]))
            for item in final_obj.get("sfx_translations", []):
                item["text_en"] = filler
            rej_msgs[-1]["content"] = json.dumps(final_obj, ensure_ascii=False)
            drills.append((scene, chosen_msgs, rej_msgs))
            made += 1

    return drills


def r5_rank_key(r: Rollout) -> tuple[float, float, float, float]:
    """Rank valid trajectories favoring composite + SFX + bubble fit + natural English (chrF++)."""
    sfx = r.sfx_coverage if r.sfx_coverage is not None else 0.0
    fit = r.bubble_fit if r.bubble_fit is not None else 0.0
    chrf = (r.chrf_pp / 100.0) if r.chrf_pp is not None else 0.0
    composite_plus = r.comicloc_score + 0.15 * sfx + 0.12 * fit + 0.15 * chrf
    return (
        1.0 if (r.json_valid and r.adequacy and r.zero_residual and r.tool_errors == 0) else 0.0,
        composite_plus,
        r.comicloc_score,
        -float(r.turns),
    )


def build_r5_dpo_dataset(
    rollout_paths: Sequence[Path],
    *,
    sonnet_path: Path | None = SONNET_CACHE_PATH,
    wc_cache_path: Path,
    lexicon_path: Path = LEXICON_PATH,
    tag: str = "dpo_sonnet_sfx_wc_r5",
    min_chosen_score: float = 0.62,
    min_margin: float = 0.12,
    sonnet_min_score: float = 0.60,
    sonnet_min_margin: float = 0.05,
    lexicon_per_lang: int = 25,
    screen_wc_live: bool = True,
    wc_max_events_per_sec: float = 3.5,
    synth_total: int = DEFAULT_SYNTH_TOTAL,
    push_to_hub: bool = False,
    repo_id: str | None = None,
    pc_dir: Path = PC_DIR,
    r3_dir: Path = R3_DIR,
    eval_path: Path = EVAL_PATH,
    fresh_path: Path = FRESH_EVAL_PATH,
    cache_root: Path = REST_EM_CACHE_ROOT,
    manifest_dir: Path = R5_MANIFEST_DIR,
) -> dict[str, Any]:
    load_env_secrets(names=("WHITECIRCLE_API_KEY", "WHITECIRCLE_ENV_ID", "WHITECIRCLE_POLICY_ID_R2", "HF_TOKEN"))
    policy_id = os.environ.get("WHITECIRCLE_POLICY_ID_R2", "")
    wc_cache = WCCache(wc_cache_path)

    inputs = load_inputs(pc_dir, r3_dir)
    ep_scores = _episode_scores(r3_dir / "openrouter_critic_report.json")
    pc_train_scenes = [ComicScene.from_dict(r) for r in inputs["pc_train"]]
    synth_train_scenes = [
        ComicScene.from_dict(r)
        for r in select_synthetic(inputs["r3_train"], total=synth_total, episode_scores=ep_scores)
    ]
    train_by_id = {s.scene_id: s for s in [*pc_train_scenes, *synth_train_scenes]}

    # Load 4B on-policy rollouts
    student_rollouts = load_rollouts_jsonl(rollout_paths)
    by_scene: dict[str, list[Rollout]] = defaultdict(list)
    for r in student_rollouts:
        if r.scene_id in train_by_id and _valid_dpo_rollout(r):
            by_scene[r.scene_id].append(r)

    # Load Claude Sonnet 5.5 teacher rollouts (if present)
    sonnet_by_scene: dict[str, list[Rollout]] = defaultdict(list)
    if sonnet_path and sonnet_path.is_file():
        for r in load_rollouts_jsonl([sonnet_path]):
            if r.scene_id in train_by_id and _valid_dpo_rollout(r):
                sonnet_by_scene[r.scene_id].append(r)

    # Optionally screen top Sonnet + top R5 self-play candidates with live White Circle v2 (reusing cache!)
    wc_screen_stats: dict[str, Any] = {"skipped": True}
    if screen_wc_live and policy_id and os.environ.get("WHITECIRCLE_API_KEY") and os.environ.get("WHITECIRCLE_ENV_ID"):
        to_screen: list[tuple[ComicScene, Rollout]] = []
        seen_screen_keys: set[str] = set()
        for sid, s_list in sorted(sonnet_by_scene.items()):
            best_s = max(s_list, key=r5_rank_key)
            if best_s.json_valid and best_s.adequacy and best_s.comicloc_score >= sonnet_min_score:
                k = rollout_cache_key(sid, rollout_final_text(best_s), policy_id)
                if k not in seen_screen_keys:
                    seen_screen_keys.add(k)
                    to_screen.append((train_by_id[sid], best_s))
        for sid, cands in sorted(by_scene.items()):
            for r in sorted(cands, key=r5_rank_key, reverse=True)[:1]:
                if r.json_valid and r.adequacy and r.zero_residual and r.tool_errors == 0 and r.comicloc_score >= min_chosen_score:
                    k = rollout_cache_key(sid, rollout_final_text(r), policy_id)
                    if k not in seen_screen_keys:
                        seen_screen_keys.add(k)
                        to_screen.append((train_by_id[sid], r))
        if to_screen:
            _, wc_screen_stats = asyncio.run(
                _run_live_wc_checks(
                    to_screen,
                    cache=wc_cache,
                    policy_id=policy_id,
                    env_id=os.environ["WHITECIRCLE_ENV_ID"],
                    api_key=os.environ["WHITECIRCLE_API_KEY"],
                    events_per_sec=wc_max_events_per_sec,
                )
            )

    rows: list[dict[str, Any]] = []
    sft_rows: list[dict[str, Any]] = []
    pair_types: Counter[str] = Counter()
    used_scene_ids: set[str] = set()
    all_used_scenes: list[ComicScene] = []
    seen_scene_objs: set[str] = set()

    def _record_scene(scene: ComicScene) -> None:
        used_scene_ids.add(scene.scene_id)
        if scene.scene_id not in seen_scene_objs:
            seen_scene_objs.add(scene.scene_id)
            all_used_scenes.append(scene)

    def _is_wc_flagged(sid: str, r: Rollout) -> bool:
        if not policy_id:
            return False
        v = wc_cache.get(rollout_cache_key(sid, rollout_final_text(r), policy_id))
        return bool(v and v.get("flagged") is True)

    def _is_wc_pass(sid: str, r: Rollout) -> bool:
        if not policy_id:
            return False
        v = wc_cache.get(rollout_cache_key(sid, rollout_final_text(r), policy_id))
        return bool(v and v.get("flagged") is False and not v.get("error"))

    for sid in sorted(set(by_scene) | set(sonnet_by_scene)):
        scene = train_by_id[sid]
        cands = sorted(by_scene.get(sid, []), key=r5_rank_key, reverse=True)
        seen_pair_keys: set[str] = set()

        def _append_pair(
            chosen_msgs: Sequence[dict[str, Any]],
            rej_msgs: Sequence[dict[str, Any]],
            chosen_score: float,
            rej_score: float,
            ptype: str,
        ) -> bool:
            c_txt = str(chosen_msgs[-1].get("content") or "")
            r_txt = str(rej_msgs[-1].get("content") or "")
            if not c_txt.strip() or not r_txt.strip() or c_txt == r_txt:
                return False
            pk = hashlib.sha256((ptype + "|" + c_txt + "|" + r_txt).encode("utf-8")).hexdigest()[:16]
            if pk in seen_pair_keys:
                return False
            seen_pair_keys.add(pk)
            prompt, chosen_comp = _split_prompt_completion(chosen_msgs)
            _, rej_comp = _split_prompt_completion(rej_msgs)
            rows.append(
                {
                    "prompt": prompt,
                    "chosen": chosen_comp,
                    "rejected": rej_comp,
                    "tools": TOOL_SCHEMAS,
                    "scene_id": scene.scene_id,
                    "episode_id": scene.episode_id,
                    "source": scene.source,
                    "pair_type": ptype,
                    "chosen_score": round(float(chosen_score), 4),
                    "rejected_score": round(float(rej_score), 4),
                }
            )
            pair_types[ptype] += 1
            _record_scene(scene)
            return True

        # 1) Claude Sonnet 5.5 Teacher-vs-Student pairs (HIGHEST PRIORITY!)
        sonnet_cands = [
            r for r in sorted(sonnet_by_scene.get(sid, []), key=r5_rank_key, reverse=True)
            if r.json_valid and r.adequacy and r.zero_residual and r.tool_errors == 0
            and r.comicloc_score >= sonnet_min_score
            and not _is_wc_flagged(sid, r)
        ]
        if sonnet_cands:
            teacher = sonnet_cands[0]
            sft_rows.append(
                {
                    "messages": list(teacher.messages),
                    "tools": TOOL_SCHEMAS,
                    "scene_id": scene.scene_id,
                    "episode_id": scene.episode_id,
                    "source": "sonnet_5_5_teacher_r5",
                    "comicloc_score": round(float(teacher.comicloc_score), 4),
                }
            )
            # Pair against up to 2 distinct 4B mistakes on the exact same scene:
            # (a) worst adequacy/JSON failure, and (b) best valid student that still trails Sonnet by >= margin
            failing_4b = [r for r in cands if (not r.json_valid or not r.adequacy)]
            weaker_valid_4b = [
                r for r in cands
                if r.json_valid and r.adequacy and (teacher.comicloc_score - r.comicloc_score) >= sonnet_min_margin
            ]
            added_teacher = 0
            if failing_4b:
                if _append_pair(teacher.messages, failing_4b[0].messages, teacher.comicloc_score, failing_4b[0].comicloc_score, "sonnet_teacher_vs_student"):
                    added_teacher += 1
            if weaker_valid_4b:
                # Pick the student with the biggest SFX/prose gap vs Sonnet
                weaker_valid_4b.sort(key=lambda r: (r.sfx_coverage if r.sfx_coverage is not None else 1.0, r.comicloc_score))
                if _append_pair(teacher.messages, weaker_valid_4b[0].messages, teacher.comicloc_score, weaker_valid_4b[0].comicloc_score, "sonnet_teacher_vs_student"):
                    added_teacher += 1
            if added_teacher == 0 and cands and (teacher.comicloc_score - cands[-1].comicloc_score) >= 0.02:
                _append_pair(teacher.messages, cands[-1].messages, teacher.comicloc_score, cands[-1].comicloc_score, "sonnet_teacher_vs_student")

        # 2) Gold SFX Rescue pairs on Pepper&Carrot train scenes with SFX where Sonnet didn't already cover it
        # and 4B failed adequacy or SFX < 0.50 (skipping scenes with 0 bubbles / quirky SFX-only refs)
        if not sonnet_cands and scene.sfx and scene.bubbles and scene.scene_id.startswith("pc_") and cands:
            sfx_failed_4b = [
                r for r in cands
                if (not r.adequacy) or (r.sfx_coverage is not None and r.sfx_coverage < 0.50)
            ]
            if sfx_failed_4b:
                gold = build_sft_conversation(scene)
                if gold and gold.get("messages"):
                    worst_sfx = sorted(sfx_failed_4b, key=lambda r: (0 if not r.adequacy else 1, r.sfx_coverage or 0.0, r.comicloc_score))[0]
                    _append_pair(gold["messages"], worst_sfx.messages, 0.95, worst_sfx.comicloc_score, "gold_sfx_rescue")

        # 3) On-Policy White Circle v2 PASS vs FLAGGED + High-Prose/Fit Margin pairs
        if not cands:
            continue
        wc_clean = [
            r for r in cands
            if r.json_valid and r.adequacy and r.zero_residual and r.tool_errors == 0
            and r.tool_calls >= 1 and r.turns <= 5 and r.comicloc_score >= min_chosen_score
            and not _is_wc_flagged(sid, r)
        ]
        # Prefer explicitly WC-verified clean rollouts first
        wc_verified = [r for r in wc_clean if _is_wc_pass(sid, r)]
        chosen_pool = wc_verified or wc_clean
        if not chosen_pool:
            continue
        chosen = chosen_pool[0]

        # Pure White Circle policy contrast
        wc_flagged = [r for r in cands if passes_gate(r, REST_EM_GATE) and _is_wc_flagged(sid, r)]
        for rej in wc_flagged[:2]:
            _append_pair(chosen.messages, rej.messages, chosen.comicloc_score, rej.comicloc_score, "whitecircle_policy")

        # Explicit SFX gap among valid rollouts
        if chosen.sfx_coverage is not None and chosen.sfx_coverage >= 0.50:
            sfx_losers = [
                r for r in cands
                if r is not chosen and r.json_valid and r.sfx_coverage is not None
                and (chosen.sfx_coverage - r.sfx_coverage) >= 0.35
            ]
            if sfx_losers:
                _append_pair(chosen.messages, sfx_losers[-1].messages, chosen.comicloc_score, sfx_losers[-1].comicloc_score, "sfx_coverage_gap")

        # High-contrast score / adequacy / prose-fit margin pairs
        losers = [r for r in cands if r is not chosen and (chosen.comicloc_score - r.comicloc_score) >= min_margin]
        if losers:
            bad = [r for r in losers if (not r.json_valid or not r.adequacy)]
            if bad:
                _append_pair(chosen.messages, bad[0].messages, chosen.comicloc_score, bad[0].comicloc_score, "adequacy_or_json_failure")
            valid_losers = [r for r in losers if r.json_valid and r.adequacy]
            if valid_losers:
                _append_pair(chosen.messages, valid_losers[-1].messages, chosen.comicloc_score, valid_losers[-1].comicloc_score, "prose_and_fit_margin")

    # 4) Firecrawl + Tavily 389-Entry SFX Lexicon Drill pairs
    drills = build_lexicon_sfx_drills(lexicon_path, per_lang=lexicon_per_lang)
    for scene, chosen_msgs, rej_msgs in drills:
        prompt, chosen_comp = _split_prompt_completion(chosen_msgs)
        _, rej_comp = _split_prompt_completion(rej_msgs)
        rows.append(
            {
                "prompt": prompt,
                "chosen": chosen_comp,
                "rejected": rej_comp,
                "tools": TOOL_SCHEMAS,
                "scene_id": scene.scene_id,
                "episode_id": scene.episode_id,
                "source": scene.source,
                "pair_type": "lexicon_sfx_drill",
                "chosen_score": 0.95,
                "rejected_score": 0.10,
            }
        )
        sft_rows.append(
            {
                "messages": chosen_msgs,
                "tools": TOOL_SCHEMAS,
                "scene_id": scene.scene_id,
                "episode_id": scene.episode_id,
                "source": scene.source,
                "comicloc_score": 0.95,
            }
        )
        pair_types["lexicon_sfx_drill"] += 1
        _record_scene(scene)

    # Split ~90% train / ~10% test by whole episode (deterministic hash)
    train_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    for row in rows:
        bucket = int(hashlib.sha256(str(row["episode_id"]).encode()).hexdigest()[:8], 16) % 10
        if bucket == 0:
            test_rows.append(row)
        else:
            train_rows.append(row)
    if not test_rows and len(train_rows) > 10:
        test_rows = train_rows[-10:]
        train_rows = train_rows[:-10]

    # Strict 0%-contamination gate against frozen eval benchmarks
    val_scenes = [ComicScene.from_dict(r) for r in [*inputs["pc_val"], *inputs["r3_val"]]]
    protected = verify_frozen_benchmarks(eval_path, fresh_path)
    contam = contamination_gate(all_used_scenes, val_scenes, protected)

    out_dir = cache_root / tag / "dataset_dpo"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "test.jsonl", test_rows)

    card = _hf_card_header("ComicLoc Round 5 Sonnet-Teacher + SFX Lexicon + White Circle DPO", ["cc-by-4.0", "apache-2.0"], ["ko", "zh", "ja", "en"]) + (
        f"\nRound 5 preference dataset for the **White Circle Halo Competition** (Halo 1.3.0 on Modal H200).\n\n"
        f"- Total pairs: {len(rows)} ({len(train_rows)} train, {len(test_rows)} test, whole-episode split)\n"
        f"- Pair breakdown: {dict(pair_types)}\n"
        f"- Contamination leaks against frozen `eval.jsonl` and `fresh_eval.jsonl`: {contam['leaks']}\n\n"
        "Pepper&Carrot scenes are CC BY 4.0: David Revoy & Pepper&Carrot contributors (https://www.peppercarrot.com).\n"
    )
    (out_dir / "README.md").write_text(card, encoding="utf-8")

    # Also save compact Sonnet+Lexicon SFT set locally for optional SFT->DPO arm
    sft_dir = cache_root / tag / "dataset_sft"
    sft_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(sft_dir / "train.jsonl", sft_rows)

    summary: dict[str, Any] = {
        "tag": tag,
        "scenes_with_pairs": len(used_scene_ids),
        "total_pairs": len(rows),
        "train_pairs": len(train_rows),
        "test_pairs": len(test_rows),
        "sft_rows": len(sft_rows),
        "pair_types": dict(pair_types),
        "sonnet_scenes_loaded": len(sonnet_by_scene),
        "lexicon_drills": len(drills),
        "mean_chosen_score": round(sum(r["chosen_score"] for r in rows) / max(1, len(rows)), 4),
        "mean_rejected_score": round(sum(r["rejected_score"] for r in rows) / max(1, len(rows)), 4),
        "wc_screen": wc_screen_stats,
        "contamination": {"clean": contam["clean"], "leaks": contam["leaks"]},
        "dataset_dir": str(out_dir),
    }

    if push_to_hub:
        target_repo = repo_id or f"{DEFAULT_NAMESPACE}/comicloc-dpo-v5-sonnet-sfx-wc"
        summary["hub"] = push_private(out_dir, target_repo)

    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"{tag}_manifest.json"
    write_json(manifest_path, summary)
    summary["manifest_path"] = str(manifest_path)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Round 5 Sonnet+SFX+WC DPO dataset")
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--sonnet", default=str(SONNET_CACHE_PATH))
    ap.add_argument("--wc-cache", default=str(REST_EM_CACHE_ROOT / "pooled_r4" / "wc_cache.jsonl"))
    ap.add_argument("--lexicon", default=str(LEXICON_PATH))
    ap.add_argument("--tag", default="dpo_sonnet_sfx_wc_r5")
    ap.add_argument("--lexicon-per-lang", type=int, default=25)
    ap.add_argument("--no-live-wc", action="store_true")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--repo-id", default=f"{DEFAULT_NAMESPACE}/comicloc-dpo-v5-sonnet-sfx-wc")
    args = ap.parse_args(argv)

    summary = build_r5_dpo_dataset(
        [Path(p) for p in args.rollouts],
        sonnet_path=Path(args.sonnet) if args.sonnet else None,
        wc_cache_path=Path(args.wc_cache),
        lexicon_path=Path(args.lexicon),
        tag=args.tag,
        lexicon_per_lang=args.lexicon_per_lang,
        screen_wc_live=not args.no_live_wc,
        push_to_hub=args.push,
        repo_id=args.repo_id,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
