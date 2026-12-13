"""R5 teacher trajectories: Claude Sonnet 5.5 (OpenRouter) on the hardest Pepper&Carrot *training* scenes.

Runs the frozen ComicLoc multi-turn harness (``run_conversations`` with the ``env`` contract: the same system prompt
and four deterministic tools as the REST-EM rollouts; ``max_turns=6``, seed 501, temperature 0.7, top_p 0.8, 1536 new
tokens) one scene per worker, and appends one scored record per finished scene to
``~/.cache/comicloc/r5_sonnet_teacher/rollouts.jsonl`` in the ``rest_em/*/rollouts.jsonl`` schema plus teacher
fields (``source_lang``, ``tools``, ``final_text``, ``parse_errors``, ``model``, ``cost_usd``).

Spend: reuses ``run_frontier_ceilings.OpenRouterClient`` (OpenRouter-reported ``usage.cost`` per call, persistent
ledger, every call refused *before* it is sent if ledger + in-flight + its worst case would pass ``--max-spend-usd``).
Responses are cached by payload hash, so a rerun resumes for free.

Leakage: only ``split == "train"`` ``pc_*`` scenes are eligible, and the run aborts before any API call if a selected
scene_id or episode_id appears in the held-out ``eval.jsonl`` or ``fresh_eval.jsonl`` (read for ids only).

    uv run python scripts/collect_sonnet_teacher_r5.py --dry-run
    uv run python scripts/collect_sonnet_teacher_r5.py --limit 3            # pilot
    uv run python scripts/collect_sonnet_teacher_r5.py --limit 160          # full (resumes)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from comicloc.eval.harness import resolve_contract, run_conversations
from comicloc.pipeline.distill_r4 import score_rollout, to_sft_messages
from comicloc.eval.metrics import score_scene
from comicloc.schema import ComicScene
from run_frontier_ceilings import (
    BudgetExceeded, Ledger, OpenRouterBackend, OpenRouterClient, assert_no_secrets, conversation_cost,
    fetch_live_models, model_pricing, read_env_file,
)

MODEL = "anthropic/claude-sonnet-5.5"
SEED = 501
MAX_TURNS = 6
LANGS = ("ko", "zh", "ja")
HOME_CACHE = Path.home() / ".cache" / "comicloc"
TRAIN_SCENES = HOME_CACHE / "rest_em" / "train_scenes.jsonl"
STUDENT_ROLLOUTS = HOME_CACHE / "rest_em" / "r4_dpo_wc_ep2" / "rollouts.jsonl"
CACHE_DIR = HOME_CACHE / "r5_sonnet_teacher"
OUT_ROLLOUTS = CACHE_DIR / "rollouts.jsonl"
MANIFEST = REPO / "data" / "built-r5" / "sonnet_teacher_manifest.json"
HELDOUT_FILES = (REPO / "data/built/comicloc-scenes/eval.jsonl", REPO / "data/built/comicloc-scenes/fresh_eval.jsonl")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def student_scores() -> dict[str, float]:
    """Mean 4B ``comicloc_score`` per scene over all seeds."""
    by: dict[str, list[float]] = defaultdict(list)
    for r in read_jsonl(STUDENT_ROLLOUTS):
        by[r["scene_id"]].append(float(r["comicloc_score"]))
    return {k: mean(v) for k, v in by.items()}


def rank_scenes(rows: list[dict[str, Any]], s4b: dict[str, float]) -> list[dict[str, Any]]:
    """P1 (SFX+bubbles, 4B<0.78) > P2 (>=2 SFX) > P3 (>=4 bubbles, 4B<0.72); per language, then ko/zh/ja round-robin."""
    def prio(r: dict[str, Any]) -> int | None:
        nb, ns, sc = len(r["bubbles"]), len(r["sfx"]), s4b.get(r["scene_id"], 0.0)
        if ns >= 1 and nb >= 1 and sc < 0.78:
            return 1
        if ns >= 2:
            return 2
        if nb >= 4 and sc < 0.72:
            return 3
        return None

    queues: dict[str, list[dict[str, Any]]] = {lang: [] for lang in LANGS}
    for r in rows:
        p = prio(r)
        if p is not None:
            queues[r["source_lang"]].append({**r, "_prio": p})
    for q in queues.values():
        q.sort(key=lambda r: (r["_prio"], s4b.get(r["scene_id"], 0.0), -len(r["sfx"]), r["scene_id"]))
    ranked: list[dict[str, Any]] = []
    while any(queues.values()):
        for lang in LANGS:
            if queues[lang]:
                ranked.append(queues[lang].pop(0))
    return ranked


def assert_no_eval_overlap(selected: list[dict[str, Any]]) -> None:
    held_scenes: set[str] = set()
    held_eps: set[str] = set()
    for path in HELDOUT_FILES:
        for r in read_jsonl(path):
            held_scenes.add(r["scene_id"])
            held_eps.add(r["episode_id"])
    bad_s = {r["scene_id"] for r in selected} & held_scenes
    bad_e = {r["episode_id"] for r in selected} & held_eps
    bad_split = [r["scene_id"] for r in selected if r.get("split") != "train" or not r["scene_id"].startswith("pc_")]
    if bad_s or bad_e or bad_split:
        raise SystemExit(f"ABORT: eval overlap scenes={sorted(bad_s)[:5]} episodes={sorted(bad_e)[:5]} "
                         f"non-train={bad_split[:5]}")


def build_record(scene: ComicScene, conv: Any) -> dict[str, Any]:
    r = score_rollout(scene, conv, SEED, max_turns=MAX_TURNS)
    rec = {k: getattr(r, k) for k in r.__dataclass_fields__}
    score = score_scene(scene, conv.final_text, trajectory=conv.messages)
    rec.update({
        "status": "ok" if conv.final_text is not None else "no_answer",
        "error": None,
        "source_lang": scene.source_lang,
        "messages": to_sft_messages(conv.messages),  # full trajectory even without a final answer
        "tools": conv.tools,
        "final_text": conv.final_text,
        "parse_errors": score.parse_errors,
        "model": MODEL,
        "source_model": "sonnet55_teacher_r5",
        "cost_usd": conversation_cost(conv)["cost_usd"],
        "cost": conversation_cost(conv),
    })
    return rec


def write_manifest(ranked_ids: list[str], attempted: int, ledger: Ledger, s4b: dict[str, float],
                   secrets: list[str], stop_reason: str | None) -> dict[str, Any]:
    recs = read_jsonl(OUT_ROLLOUTS) if OUT_ROLLOUTS.is_file() else []
    def m(key: str) -> float | None:
        vals = [r[key] for r in recs if r.get(key) is not None]
        return round(mean(vals), 4) if vals else None
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": MODEL, "seed": SEED, "max_turns": MAX_TURNS, "temperature": 0.7, "top_p": 0.8,
        "max_new_tokens": 1536, "contract": "comicloc.env",
        "rollouts_path": str(OUT_ROLLOUTS).replace(str(Path.home()), "~"),
        "candidate_scenes_ranked": len(ranked_ids),
        "scenes_attempted": attempted, "scenes_completed": len(recs),
        "scenes_answered": sum(r["final_text"] is not None for r in recs),
        "stop_reason": stop_reason,
        "openrouter_cost_usd": round(ledger.total(), 6),
        "openrouter_billed_calls": len(ledger.entries),
        "per_language": dict(Counter(r["source_lang"] for r in recs)),
        "mean_sonnet_score": m("comicloc_score"),
        "mean_4b_score_same_scenes": round(mean(s4b.get(r["scene_id"], 0.0) for r in recs), 4) if recs else None,
        "mean_sfx_coverage": m("sfx_coverage"), "mean_bubble_fit": m("bubble_fit"), "mean_chrf_pp": m("chrf_pp"),
        "mean_bubble_coverage": m("bubble_coverage"), "json_valid_rate": m("json_valid"),
        "per_language_scores": {
            lang: {"n": len(sub), "sonnet": round(mean(r["comicloc_score"] for r in sub), 4),
                   "r4_4b": round(mean(s4b.get(r["scene_id"], 0.0) for r in sub), 4)}
            for lang in LANGS if (sub := [r for r in recs if r["source_lang"] == lang])
        },
        "zero_eval_overlap": True,
    }
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    assert_no_secrets(text, secrets)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(text, encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=160, help="total scenes in the rollouts file to reach")
    ap.add_argument("--max-spend-usd", type=float, default=5.50)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--env-file", default=".env")
    args = ap.parse_args()

    rows = [r for r in read_jsonl(TRAIN_SCENES) if r["scene_id"].startswith("pc_") and r.get("split") == "train"]
    s4b = student_scores()
    ranked = rank_scenes(rows, s4b)
    selected = ranked[:args.limit]
    assert_no_eval_overlap(ranked)  # every candidate, before any API call
    print(f"pc train scenes={len(rows)} ranked candidates={len(ranked)} "
          f"prio={dict(Counter(r['_prio'] for r in ranked))} selected={len(selected)} "
          f"langs={dict(Counter(r['source_lang'] for r in selected))} zero_eval_overlap=True")

    done = {r["scene_id"] for r in read_jsonl(OUT_ROLLOUTS)} if OUT_ROLLOUTS.is_file() else set()
    todo = [r for r in selected if r["scene_id"] not in done]
    print(f"already done={len(done)} todo={len(todo)}")
    if args.dry_run:
        for r in selected[:12]:
            print(f"  {r['scene_id']} p{r['_prio']} b={len(r['bubbles'])} s={len(r['sfx'])} 4b={s4b.get(r['scene_id'], 0):.3f}")
        return 0

    env_file = read_env_file(REPO / args.env_file)
    secrets = [v for v in env_file.values() if v]
    api_key = (os.environ.get("OPENROUTER_API_KEY") or env_file.get("OPENROUTER_API_KEY") or "").strip()
    if not api_key:
        print("missing OPENROUTER_API_KEY", file=sys.stderr)
        return 2
    secrets.append(api_key)
    live = fetch_live_models()
    if MODEL not in live:
        print(f"{MODEL} not in live OpenRouter catalog", file=sys.stderr)
        return 2
    ledger = Ledger(CACHE_DIR / "spend_ledger.json")
    client = OpenRouterClient(api_key, ledger=ledger, cache_dir=CACHE_DIR, cap_usd=args.max_spend_usd,
                              pricing={MODEL: model_pricing(live, MODEL)})
    backend = OpenRouterBackend(MODEL, client, concurrency=1)
    contract = resolve_contract("env")
    print(f"ledger so far ${ledger.total():.4f} / cap ${args.max_spend_usd:.2f}")

    write_lock = threading.Lock()
    stop = threading.Event()
    stop_reason: list[str] = []
    attempted = 0

    def one(row: dict[str, Any]) -> str:
        if stop.is_set():
            return "skipped"
        scene = ComicScene.from_dict({k: v for k, v in row.items() if k != "_prio"})
        try:
            conv = run_conversations(backend, [scene], SEED, max_turns=MAX_TURNS, contract=contract)[0]
        except BudgetExceeded as exc:
            stop.set()
            stop_reason.append(str(exc))
            return "budget"
        except Exception as exc:  # noqa: BLE001 - one bad scene must not kill the batch
            return f"error:{type(exc).__name__}:{str(exc)[:120]}"
        rec = build_record(scene, conv)
        line = json.dumps(rec, ensure_ascii=False)
        assert_no_secrets(line, secrets)
        with write_lock:
            OUT_ROLLOUTS.parent.mkdir(parents=True, exist_ok=True)
            with OUT_ROLLOUTS.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        print(f"  {scene.scene_id} score={rec['comicloc_score']:.3f} 4b={s4b.get(scene.scene_id, 0):.3f} "
              f"turns={rec['turns']} tools={rec['tool_calls']} cost=${rec['cost_usd']:.4f} "
              f"ledger=${ledger.total():.4f}", flush=True)
        return "ok"

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [pool.submit(one, r) for r in todo]
        for f in as_completed(futs):
            res = f.result()
            if res != "skipped":
                attempted += 1
            if res.startswith("error"):
                print(f"  {res}", flush=True)

    manifest = write_manifest([r["scene_id"] for r in ranked], attempted + len(done), ledger, s4b, secrets,
                              stop_reason[0] if stop_reason else None)
    print(json.dumps({k: v for k, v in manifest.items() if k != "created_at"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
