"""Offline tests for the Round 4 gpt-4.1 best-of-N distillation pipeline (no network, no API spend)."""
from __future__ import annotations

import io
import json
import re
import urllib.error
from pathlib import Path

import pytest

from comicloc.env.sft_builder import build_sft_conversation
from comicloc.env.tools import TOOL_SCHEMAS, EpisodeState, dispatch_tool, tool_result_text
from comicloc.eval.harness import resolve_contract, run_conversations
from comicloc.pipeline import distill_r4 as d
from comicloc.schema import ComicScene

ROOT = Path(__file__).resolve().parents[1]
PC_TRAIN = ROOT / "data" / "peppercarrot" / "train.jsonl"
MANIFEST = ROOT / "data" / "built-r4" / "distill_manifest.json"
CONTAM = ROOT / "data" / "built-r4" / "distill_contamination_report.json"


def _pc_scenes(n: int = 4) -> list[ComicScene]:
    rows = [json.loads(line) for line in PC_TRAIN.read_text(encoding="utf-8").splitlines() if line.strip()]
    scenes = [ComicScene.from_dict(r) for r in rows]
    return [s for s in scenes if build_sft_conversation(s) is not None][:n]


def _mock_rollout(scene: ComicScene, seed: int = 101) -> d.Rollout:
    (conv,) = run_conversations(_tool_driving_backend(), [scene], seed, max_turns=6, contract=resolve_contract("env"))
    return d.score_rollout(scene, conv, seed)


def _tool_driving_backend():
    """A deterministic teacher that calls tools for two turns (glossary, fit) and then answers with references."""

    class Teacher:
        name = "test-teacher"

        def generate(self, convs, seed):
            out = []
            for c in convs:
                n = sum(m["role"] == "assistant" for m in c.messages)
                s = c.scene
                if n == 0:
                    out.append('<tool_call>\n{"name": "lookup_glossary", "arguments": {"terms": []}}\n</tool_call>')
                elif n == 1:
                    calls = [{"name": "check_bubble_fit", "arguments": {"bubble_id": b.id, "candidate_text": b.reference_en}}
                             for b in s.bubbles[:2]]
                    out.append("Checking fit.\n" + "\n".join(f"<tool_call>\n{json.dumps(x)}\n</tool_call>" for x in calls))
                else:
                    out.append(json.dumps({
                        "scene_id": s.scene_id,
                        "translations": [{"id": b.id, "text_en": b.reference_en} for b in s.bubbles],
                        "sfx_translations": [{"id": x.id, "text_en": x.reference_en} for x in s.sfx],
                        "glossary_updates": {},
                    }, ensure_ascii=False))
            return out

    return Teacher()


# ---------------------------------------------------------------------------------------------------------------------
# Schema compatibility with sft_builder.py
# ---------------------------------------------------------------------------------------------------------------------


def test_gold_builder_rows_pass_the_validator():
    for scene in _pc_scenes(6):
        row = build_sft_conversation(scene, enable_continuity_repair=False)
        assert d.validate_sft_row(row) == []
        assert d.assistant_turns(row) <= 5


def test_distilled_rows_match_sft_builder_schema_exactly():
    scene = _pc_scenes(1)[0]
    (conv,) = run_conversations(_tool_driving_backend(), [scene], 101, max_turns=6, contract=resolve_contract("env"))
    r = d.score_rollout(scene, conv, 101)
    row = d.distilled_row(scene, r)
    gold = build_sft_conversation(scene, enable_continuity_repair=False)

    assert d.validate_sft_row(row) == []
    assert row["tools"] == gold["tools"] == TOOL_SCHEMAS
    assert row["messages"][:2] == gold["messages"][:2]  # identical system + user prompt
    assert {k for k in gold if k != "sft_demo"} <= set(row)  # every builder metadata column is present

    def shapes(msgs):
        out = set()
        for m in msgs:
            out.add((m["role"], tuple(sorted(m))))
            for tc in m.get("tool_calls") or []:
                out.add(("call", tuple(sorted(tc)), tuple(sorted(tc["function"])), type(tc["function"]["arguments"])))
        return out

    assert shapes(row["messages"]) <= shapes(gold["messages"])
    call_ids = [tc["id"] for m in row["messages"] for tc in m.get("tool_calls") or []]
    assert call_ids == [f"call_{i}" for i in range(len(call_ids))]  # sft_builder numbering

    # Every tool message is the real env output: replaying the calls reproduces them byte for byte.
    state = EpisodeState.from_scene(scene)
    results = {}
    for m in row["messages"]:
        for tc in m.get("tool_calls") or []:
            results[tc["id"]] = tool_result_text(dispatch_tool(state, tc["function"]["name"], tc["function"]["arguments"]))
    for m in row["messages"]:
        if m["role"] == "tool":
            assert m["content"] == results[m["tool_call_id"]]
    json.loads(row["messages"][-1]["content"])  # bare JSON final


def test_validator_rejects_harness_native_dict_arguments_and_fenced_final():
    scene = _pc_scenes(1)[0]
    (conv,) = run_conversations(_tool_driving_backend(), [scene], 101, max_turns=6, contract=resolve_contract("env"))
    raw = {"messages": conv.messages, "tools": TOOL_SCHEMAS}  # harness keeps arguments as dicts, ids call_<turn>_<k>
    assert "msg2_arguments_not_json_string" in d.validate_sft_row(raw)
    fixed = {"messages": d.to_sft_messages(conv.messages), "tools": TOOL_SCHEMAS}
    assert d.validate_sft_row(fixed) == []
    fixed["messages"][-1]["content"] = "```json\n" + fixed["messages"][-1]["content"] + "\n```"
    assert "final_not_strict_json" in d.validate_sft_row(fixed)


# ---------------------------------------------------------------------------------------------------------------------
# Rejection-sampling gate
# ---------------------------------------------------------------------------------------------------------------------


def _passing() -> d.Rollout:
    r = _mock_rollout(_pc_scenes(1)[0])
    assert d.passes_gate(r), d.gate_failures(r)
    return r


def test_gate_accepts_clean_oracle_rollout():
    r = _passing()
    assert r.turns <= 5 and r.json_valid and r.adequacy and r.comicloc_score >= 0.72


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"turns": 6}, "turn_bloat"),
        ({"adequacy": False}, "inadequate"),
        ({"json_valid": False}, "json_invalid"),
        ({"zero_residual": False}, "residual_script"),
        ({"bubble_coverage": 0.9}, "coverage"),
        ({"bubble_fit": 0.8}, "bubble_fit"),
        ({"glossary_consistency": 0.85}, "glossary"),
        ({"comicloc_score": 0.71}, "comicloc_score"),
        ({"tool_errors": 1}, "tool_errors"),
        ({"tool_calls": 0}, "no_tool_use"),
        ({"status": "budget_skipped"}, "budget_skipped"),
    ],
)
def test_gate_rejects(change, reason):
    r = _passing()
    for k, v in change.items():
        setattr(r, k, v)
    assert reason in d.gate_failures(r)
    assert not d.passes_gate(r)


def test_gate_glossary_not_applicable_is_not_a_failure():
    r = _passing()
    r.glossary_consistency = None
    assert d.passes_gate(r)


def test_failed_scenes_fall_back_to_four_turn_gold_and_upsample_prefers_distinct_trajectories():
    scenes = [s for s in _pc_scenes(20) if d.passes_gate(_mock_rollout(s))][:4]
    assert len(scenes) == 4
    rollouts = [_mock_rollout(s, seed) for s in scenes for seed in (101, 202)]
    for r in rollouts:
        if r.scene_id == scenes[0].scene_id:
            r.turns = 6  # both seeds bloat -> gold fallback
    rows, stats = d.assemble_pc_rows(scenes, rollouts, n_synth=320)
    assert stats["scenes_distilled"] == 3 and stats["scenes_gold_fallback"] == 1
    fallback = [r for r in rows if r["scene_id"] == scenes[0].scene_id]
    assert len(fallback) == 1 and fallback[0]["distill_source"] == "gold_fallback"
    assert d.assistant_turns(fallback[0]) == 4  # no continuity-repair bloat
    copies = [r for r in rows if r["upsample_copy"] == 1]
    assert 1.5 <= stats["upsample_factor_on_kept"] <= 2.0
    assert all(c["teacher_seed"] == 202 or c["teacher_seed"] == 101 for c in copies)
    for c in copies:  # a copy is the OTHER passing seed when one exists
        first = next(r for r in rows if r["scene_id"] == c["scene_id"] and r["upsample_copy"] == 0)
        assert first["teacher_seed"] != c["teacher_seed"]


def test_upsample_plan_targets_share_within_factor_range():
    assert d.upsample_plan(473, 100, 320) == 50  # 1.5x floor binds
    assert d.upsample_plan(473, 0, 320) == 0
    extra = d.upsample_plan(400, 100, 320)  # wants 122 -> clamped to 2x
    assert extra == 100


def test_select_synthetic_is_train_only_and_balanced():
    rows = [json.loads(line) for line in (ROOT / "data" / "synthetic_manhwa_r3" / "train.jsonl").read_text().splitlines()]
    picked = d.select_synthetic(rows, 320)
    langs = [r["source_lang"] for r in picked]
    assert len(picked) == 320 and sorted({langs.count(x) for x in ("ko", "zh", "ja")}) == [106, 107]
    assert all(r["split"] == "train" for r in picked)
    with pytest.raises(ValueError):
        d.select_synthetic([{**rows[0], "split": "val"}], 3)


# ---------------------------------------------------------------------------------------------------------------------
# Budget guard, cache, backoff
# ---------------------------------------------------------------------------------------------------------------------


def _fake_response(scene: ComicScene) -> dict:
    final = {"scene_id": scene.scene_id,
             "translations": [{"id": b.id, "text_en": b.reference_en} for b in scene.bubbles],
             "sfx_translations": [{"id": s.id, "text_en": s.reference_en} for s in scene.sfx],
             "glossary_updates": {}}
    return {"choices": [{"message": {"content": json.dumps(final), "tool_calls": []}}],
            "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 0, "prompt_tokens_details": {"cached_tokens": 0}}}


def test_usage_cost_prices_cached_tokens():
    assert d.usage_cost({"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000,
                         "prompt_tokens_details": {"cached_tokens": 1_000_000}}) == pytest.approx(0.5 + 8.0)


def test_budget_guard_stops_paid_calls_and_falls_back(tmp_path):
    scenes = _pc_scenes(3)
    by_id = {s.scene_id: s for s in scenes}
    calls = []

    def transport(body):
        calls.append(body)
        sid = re.search(r"Localize comic scene (\S+)", body["messages"][1]["content"]).group(1)
        return _fake_response(by_id[sid])  # $2.00 per call

    cache = d.ResponseCache(tmp_path / "responses.jsonl")
    meter = d.SpendMeter(max_spend_usd=3.0)
    backend = d.CachedOpenAIBackend(cache, meter, transport=transport)
    rollouts = d.run_rollouts(backend, scenes, [101], concurrency=1, log=lambda _: None)
    assert [r.status for r in rollouts] == ["ok", "ok", "budget_skipped"]
    assert len(calls) == 2 and meter.total_usd == pytest.approx(4.0)
    _rows, stats = d.assemble_pc_rows(scenes, rollouts, n_synth=320)
    assert stats["rollouts_budget_skipped"] == 1 and stats["scenes_gold_fallback"] >= 1

    # Rerun: prior spend is read back from the cache, cached calls still replay for $0, new calls stay blocked.
    cache2 = d.ResponseCache(tmp_path / "responses.jsonl")
    meter2 = d.SpendMeter(max_spend_usd=3.0, prior_usd=cache2.lifetime_cost)
    assert meter2.prior_usd == pytest.approx(4.0)
    backend2 = d.CachedOpenAIBackend(cache2, meter2, transport=transport)
    again = d.run_rollouts(backend2, scenes[:2], [101], concurrency=1, log=lambda _: None)
    assert [r.status for r in again] == ["ok", "ok"] and len(calls) == 2
    assert meter2.new_usd == 0.0 and meter2.cached_calls == 2
    assert [r.messages for r in again] == [r.messages for r in rollouts[:2]]
    with pytest.raises(d.BudgetExceeded):
        meter2.ensure_room()


def test_429_backoff_then_success_and_quota_is_fatal(tmp_path):
    scene = _pc_scenes(1)[0]
    attempts, sleeps = [], []

    def flaky(body):
        attempts.append(1)
        if len(attempts) < 3:
            raise urllib.error.HTTPError("u", 429, "rate", {}, io.BytesIO(b'{"error":"rate_limit"}'))
        return _fake_response(scene)

    backend = d.CachedOpenAIBackend(d.ResponseCache(tmp_path / "c.jsonl"), d.SpendMeter(10.0), transport=flaky,
                                    sleep=sleeps.append)
    (r,) = d.run_rollouts(backend, [scene], [101], concurrency=1, log=lambda _: None)
    assert r.status == "ok" and len(attempts) == 3 and len(sleeps) == 2 and sleeps[1] >= sleeps[0] >= 1.0

    def quota(body):
        raise urllib.error.HTTPError("u", 429, "quota", {}, io.BytesIO(b'{"error":{"code":"insufficient_quota"}}'))

    backend = d.CachedOpenAIBackend(d.ResponseCache(tmp_path / "q.jsonl"), d.SpendMeter(10.0), transport=quota,
                                    sleep=sleeps.append)
    out = d.run_rollouts(backend, _pc_scenes(2), [101], concurrency=1, log=lambda _: None)
    assert out[0].status == "error" and out[1].status == "budget_skipped"


# ---------------------------------------------------------------------------------------------------------------------
# --dry-run end to end
# ---------------------------------------------------------------------------------------------------------------------


def test_dry_run_builds_clean_dataset_without_api_or_push(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(d, "push_private", lambda *a, **k: pytest.fail("dry run must not push"))
    monkeypatch.setattr(d.CachedOpenAIBackend, "_http", lambda *a, **k: pytest.fail("dry run must not call the API"))
    rc = d.main(["--dry-run", "--limit", "4", "--synth-total", "9", "--out-dir", str(tmp_path), "--push-to-hub"])
    assert rc == 0
    manifest = json.loads((tmp_path / "distill_manifest.json").read_text())
    assert manifest["dry_run"] is True and manifest["spend"]["lifetime_spend_usd"] == 0.0
    assert manifest["contamination_clean"] is True and "hub" not in manifest
    train = [json.loads(x) for x in (tmp_path / "comicloc-sft-v4" / "train.jsonl").read_text().splitlines()]
    val = [json.loads(x) for x in (tmp_path / "comicloc-sft-v4" / "validation.jsonl").read_text().splitlines()]
    assert all(d.validate_sft_row(r) == [] for r in train + val if r["row_type"] != "replay")
    assert {r["row_type"] for r in train} == {"comicloc", "adversarial_injection_train", "replay"}
    train_ids = {r["scene_id"] for r in train if "scene_id" in r}
    assert not train_ids & {r["scene_id"] for r in val}
    assert manifest["train_stats"]["mean_turns"] <= d.MAX_MEAN_TURNS


# ---------------------------------------------------------------------------------------------------------------------
# Committed manifest: compact, no secrets, no eval keys, 0 leaks
# ---------------------------------------------------------------------------------------------------------------------

_SECRET_RES = (re.compile(r"sk-[A-Za-z0-9_-]{16,}"), re.compile(r"hf_[A-Za-z0-9]{20,}"),
               re.compile(r"(?i)bearer\s+\S"), re.compile(r'(?i)"[a-z_]*(api_key|hf_token|secret|password)"\s*:'))


@pytest.mark.skipif(not MANIFEST.is_file(), reason="distill manifest not built yet")
def test_committed_manifest_has_zero_leaked_keys():
    for path in (MANIFEST, CONTAM):
        text = path.read_text(encoding="utf-8")
        assert len(text) < 20_000  # compact
        assert not any(rx.search(text) for rx in _SECRET_RES), f"{path.name} contains a secret-like key"
        env = ROOT / ".env"
        if env.is_file():
            values = [ln.split("=", 1)[1].strip().strip("'\"") for ln in env.read_text().splitlines()
                      if "=" in ln and not ln.lstrip().startswith("#")]
            assert not any(len(v) >= 8 and v in text for v in values), f"{path.name} contains a .env value"
        for bench in ("eval.jsonl", "fresh_eval.jsonl"):
            ids = {json.loads(x)["scene_id"] for x in (ROOT / "data/built/comicloc-scenes" / bench).read_text().splitlines()}
            assert not any(f'"{i}"' in text for i in ids), f"{path.name} names a {bench} scene"
    manifest = json.loads(MANIFEST.read_text())
    report = json.loads(CONTAM.read_text())
    assert manifest["contamination_clean"] is True and report["clean"] is True and report["leaks"] == 0
    assert report["canonical_sha256_prefix"] == d.EXPECTED_EVAL_SHA
    assert manifest["inputs"]["splits_used_for_rollouts"] == ["train"]
    assert manifest["spend"]["lifetime_spend_usd"] <= manifest["spend"]["max_spend_usd"] + 0.5
