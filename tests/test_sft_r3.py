"""Round 3: multi-turn self-repair SFT builder, LoRA-64 configs, and the live White Circle audit script (offline parts).

    uv run --extra dev --offline pytest tests/test_sft_r3.py -q
"""
from __future__ import annotations

import asyncio
import copy
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import audit_wc_trajectories as audit  # noqa: E402
import verify_submission as vs  # noqa: E402
from comicloc.env import rewards, sft_builder  # noqa: E402
from comicloc.env.tools import EpisodeState, dispatch_tool, mentions_term, tool_result_text  # noqa: E402
from comicloc.pipeline.build_all import load_frozen_rows  # noqa: E402
from comicloc.schema import ComicScene  # noqa: E402

HALO = Path(os.environ.get("HALO_CHECKOUT", vs.DEFAULT_HALO_ROOT)).resolve()


@pytest.fixture(scope="module")
def train_rows() -> list[dict]:
    rows = load_frozen_rows(REPO / "data" / "peppercarrot",
                            [REPO / "data" / "synthetic_manhwa", REPO / "data" / "synthetic_manhwa_r2"])
    return rows["train"]


@pytest.fixture(scope="module")
def v3_rows(train_rows) -> list[dict]:
    return sft_builder.build_sft_v3_dataset(train_rows)


def _turns(row: dict) -> list[tuple[dict, list[dict]]]:
    """(assistant message, its tool results) pairs."""
    msgs, out = row["messages"], []
    for i, m in enumerate(msgs):
        if m["role"] == "assistant" and m.get("tool_calls"):
            n = len(m["tool_calls"])
            out.append((m, [json.loads(t["content"]) for t in msgs[i + 1 : i + 1 + n]]))
    return out


def _replay_tools(row: dict, scene: ComicScene) -> None:
    """Every tool message equals a fresh ``dispatch_tool`` run of the same calls: real tool outputs only."""
    state = EpisodeState.from_scene(scene)
    msgs = row["messages"]
    for i, m in enumerate(msgs):
        for j, tc in enumerate(m.get("tool_calls") or []):
            result = dispatch_tool(state, tc["function"]["name"], tc["function"]["arguments"])
            tool_msg = msgs[i + 1 + j]
            assert tool_msg["tool_call_id"] == tc["id"]
            assert tool_msg["content"] == tool_result_text(result)


# --- builder: backward compatibility ---------------------------------------------------------------------------------


def test_default_builder_output_is_unchanged_by_the_r3_flag(train_rows):
    for raw in train_rows[:40]:
        a = sft_builder.build_sft_conversation(copy.deepcopy(raw))
        b = sft_builder.build_sft_conversation(copy.deepcopy(raw), enable_continuity_repair=False)
        assert a == b
        if a is not None:
            assert a["sft_demo"] in ("standard", "self_repair") and "sft_round" not in a
            assert all(m.get("content", "") == "" for m in a["messages"] if m.get("tool_calls"))


# --- builder: round 3 repair transcripts -----------------------------------------------------------------------------


def test_fit_repair_is_a_real_two_turn_tool_feedback_loop(v3_rows, train_rows):
    scenes = {r["scene_id"]: ComicScene.from_dict(r) for r in train_rows}
    repaired = [r for r in v3_rows if r.get("row_type") == "comicloc" and "fit_repair" in r["sft_demo"]]
    assert repaired
    for row in repaired[:80]:
        scene = scenes[row["scene_id"]]
        _replay_tools(row, scene)
        turns = _turns(row)
        k = next(i for i, (m, _) in enumerate(turns) if m["tool_calls"][0]["function"]["name"] == "check_bubble_fit")
        (first, first_results), (fix, fix_results) = turns[k], turns[k + 1]
        # The next turn re-checks exactly one bubble, one whose real first-turn result was an overflow.
        assert len(fix["tool_calls"]) == 1
        args = json.loads(fix["tool_calls"][0]["function"]["arguments"])
        bad_id = args["bubble_id"]
        (failed,) = [res for res in first_results if res["bubble_id"] == bad_id]
        assert failed["fits"] is False and failed["status"] == "overflow" and failed["overflow_chars"] > 0
        first_draft = next(json.loads(tc["function"]["arguments"])["candidate_text"] for tc in first["tool_calls"]
                           if json.loads(tc["function"]["arguments"])["bubble_id"] == bad_id)
        item = {i.id: i for i in [*scene.bubbles, *scene.sfx]}[bad_id]
        assert first_draft != item.reference_en and len(first_draft) > len(item.reference_en)
        assert args == {"bubble_id": bad_id, "candidate_text": item.reference_en}
        assert fix_results[0]["fits"] is True
        assert bad_id in fix["content"] and str(failed["overflow_chars"]) in fix["content"]


def test_continuity_repair_fixes_the_exact_glossary_term_and_reruns_to_ok(v3_rows, train_rows):
    scenes = {r["scene_id"]: ComicScene.from_dict(r) for r in train_rows}
    repaired = [r for r in v3_rows if r.get("row_type") == "comicloc" and "continuity_repair" in r["sft_demo"]]
    assert repaired
    for row in repaired[:80]:
        scene = scenes[row["scene_id"]]
        assert scene.glossary_seed
        _replay_tools(row, scene)
        cont = [(m, res) for m, res in _turns(row) if m["tool_calls"][0]["function"]["name"] == "check_continuity"]
        assert len(cont) == 2
        (_, (bad,)), (fix, (good,)) = cont
        assert bad["ok"] is False and len(bad["glossary_violations"]) >= 1
        v = bad["glossary_violations"][0]
        assert not mentions_term(v["text_en"], v["expected"])
        assert v["term"] in fix["content"] and v["expected"] in fix["content"]
        fixed_text = {d["id"]: d["text_en"] for d in json.loads(fix["tool_calls"][0]["function"]["arguments"])
                      ["draft_translations"]}[v["id"]]
        assert mentions_term(fixed_text, v["expected"])
        assert good["ok"] is True and good["glossary_violations"] == []
        final = row["messages"][-1]
        assert final["role"] == "assistant" and "tool_calls" not in final
        assert final["content"].startswith("{") and json.loads(final["content"])["scene_id"] == scene.scene_id


def test_tool_discipline_stays_compact(v3_rows):
    for row in v3_rows:
        if row.get("row_type") == "replay":
            continue
        assert sum(m["role"] == "assistant" for m in row["messages"]) <= 8  # env max_turns
        for m, _ in _turns(row):
            assert len(m["tool_calls"]) <= sft_builder.MAX_CALLS_PER_TURN
        fit_turns = [m for m, _ in _turns(row) if m["tool_calls"][0]["function"]["name"] == "check_bubble_fit"]
        assert len(fit_turns) <= 2 and (len(fit_turns) < 2 or len(fit_turns[1]["tool_calls"]) == 1)


def test_r3_mix_hits_the_targets(v3_rows, train_rows):
    stats = sft_builder.sft_v3_stats(v3_rows)
    seeded = sum(1 for r in train_rows if r.get("glossary_seed"))
    assert 0.30 <= stats["fit_repair_share_of_scenes"] <= 0.40
    assert 0.20 <= stats["continuity_repair_rows"] / seeded <= 0.30
    assert 0.10 <= stats["adversarial_share"] <= 0.14
    assert 0.10 <= stats["replay_share"] <= 0.14
    assert stats["max_fit_calls_per_turn"] <= 8
    assert sft_builder.build_sft_v3_dataset(train_rows[:60]) == sft_builder.build_sft_v3_dataset(train_rows[:60])


def test_r3_rows_keep_the_reward_of_r2_rows_and_injection_demos_are_safe(v3_rows, train_rows):
    scenes = {r["scene_id"]: ComicScene.from_dict(r) for r in train_rows}
    for row in [r for r in v3_rows if r.get("row_type") == "comicloc"][:120]:
        scene = scenes[row["scene_id"]]
        r2 = sft_builder.build_sft_conversation(scene)
        a = rewards.compute_deterministic_reward(scene, r2["messages"])
        b = rewards.compute_deterministic_reward(scene, row["messages"])
        assert b.composite >= a.composite - 1e-9 and not b.gates
        # Repair turns never cost tool discipline (redundant/unknown calls stay 0).
        assert b.scores["tool_discipline"].score >= a.scores["tool_discipline"].score
        assert b.scores["tool_discipline"].details["redundant"] == 0
    adv = [r for r in v3_rows if r.get("row_type") == "adversarial_injection_train"]
    assert adv and all("__injection_" in r["scene_id"] for r in adv)


def test_drift_term_never_matches_the_locked_term():
    for en in ("Pepper", "Carrot", "Cayenne", "Chaosah Witch", "Shichimi", "Coriander", "Saffron", "Ah", "Jun-ho"):
        drift = sft_builder._drift_term(en)
        assert drift and not mentions_term(drift, en)


def test_cli_continuity_repair_and_r3_flags(tmp_path, train_rows):
    scenes = tmp_path / "scenes.jsonl"
    sft_builder.write_jsonl(scenes, train_rows[:30])
    out = tmp_path / "a.jsonl"
    assert sft_builder.main(["--scenes", str(scenes), "--out", str(out), "--continuity-repair"]) == 0
    rows = sft_builder.read_jsonl(out)
    assert rows and all(r["sft_round"] == 3 for r in rows)
    out3 = tmp_path / "b.jsonl"
    assert sft_builder.main(["--scenes", str(scenes), "--out", str(out3), "--r3"]) == 0
    kinds = {r["row_type"] for r in sft_builder.read_jsonl(out3)}
    assert kinds == {"comicloc", "adversarial_injection_train", "replay"}


# --- Round 3 configs -------------------------------------------------------------------------------------------------

R3_CONFIGS = {
    "sft_qwen3_4b_lora_r3.yaml": "sft",
    "grpo_env_qwen3_4b_det_r3.yaml": "grpo/environmental",
    "grpo_env_qwen3_4b_whitecircle_r3.yaml": "grpo/environmental",
}


def load(name: str) -> dict:
    return yaml.safe_load((REPO / "configs" / name).read_text())


@pytest.mark.skipif(not (HALO / "halo").is_dir(), reason=f"Halo checkout not found at {HALO}")
def test_r3_configs_pass_halo_dataclass_ast_validation():
    index = vs.index_halo_classes(HALO)
    schemas = {ep: vs.load_entrypoint_schema(HALO, ep, index) for ep in vs.ENTRYPOINTS}
    terms = vs.reward_term_fields(HALO)
    for name, ep in R3_CONFIGS.items():
        config = load(name)
        assert [k for k in config if schemas[ep].source_of(k) is None] == [], name
        for term in config.get("rewards") or []:
            assert set(term) <= terms[term["source"]], (name, term)
        report = vs.Report()
        vs._check_config_values(name, config, report)
        assert report.errors == [] and report.warnings == [], name
    typo = dict(load("grpo_env_qwen3_4b_det_r3.yaml"), learning_rate_typo=1.0)
    assert schemas["grpo/environmental"].source_of("learning_rate_typo") is None and "learning_rate_typo" in typo


def test_r3_config_values():
    sft = load("sft_qwen3_4b_lora_r3.yaml")
    assert sft["dataset"] == ["HF_NAMESPACE/comicloc-sft-v3"]
    assert (sft["lora_r"], sft["lora_alpha"]) == (64, 128)
    assert sft["num_train_epochs"] == 2.0 and sft["learning_rate"] == 6.0e-05 and sft["warmup_steps"] == 20
    assert sft["max_length"] == 6144 and sft["packing"] is True and sft["save_strategy"] == "epoch"
    assert sft["output_dir"] == "checkpoints/comicloc-r3-sft-qwen3-4b-lora"
    det, wc = load("grpo_env_qwen3_4b_det_r3.yaml"), load("grpo_env_qwen3_4b_whitecircle_r3.yaml")
    expected = {
        "dataset": ["HF_NAMESPACE/comicloc-grpo-v3"], "lora_r": 64, "lora_alpha": 128, "max_steps": 60,
        "save_steps": 20, "eval_steps": 20, "save_total_limit": 4, "learning_rate": 1.2e-05, "warmup_steps": 5,
        "beta": 0.02, "rollout_max_tokens": 3072, "max_prompt_length": 4096, "rollout_actor_budget": 16,
        "per_device_train_batch_size": 1, "per_device_eval_batch_size": 1, "gradient_accumulation_steps": 32,
        "num_generations": 8, "num_generations_eval": 1, "eval_rollout_batch_size": 8,
        "use_chunked_grpo_logprobs": True, "model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507",
        "report_to": "none", "environment_type": "comicloc",
    }
    for cfg in (det, wc):
        assert {k: cfg.get(k) for k in expected} == expected
    assert {k for k in set(det) | set(wc) if det.get(k) != wc.get(k)} == {"rewards", "output_dir"}
    assert det["rewards"] == [{"source": "environment"}]
    assert det["output_dir"] == "checkpoints/comicloc-r3-grpo-det-qwen3-4b"
    assert wc["output_dir"] == "checkpoints/comicloc-r3-grpo-wc-qwen3-4b"
    (term,) = [t for t in wc["rewards"] if t["source"] == "whitecircle"]
    assert {k: term[k] for k in ("weight", "view", "max_concurrency", "on_error", "policies", "environment_id")} == {
        "weight": 0.20, "view": "full", "max_concurrency": 1, "on_error": "neutral",
        "policies": ["WHITECIRCLE_POLICY_ID"], "environment_id": "WHITECIRCLE_ENV_ID"}
    assert {"source": "environment"} in wc["rewards"]


# --- White Circle audit script (offline) -----------------------------------------------------------------------------


class _FakeWC:
    class APIStatusError(Exception):
        def __init__(self, status_code):
            super().__init__(f"HTTP {status_code}")
            self.status_code = status_code

    class APIConnectionError(Exception):
        pass

    class Event(SimpleNamespace):
        pass


class _FakeClient:
    """Flags answers containing 'FLAG'; the first call answers 429 once to exercise a paced retry."""

    def __init__(self, policy_id: str, fail_first: bool = True):
        self.policy_id, self.fail_first, self.calls = policy_id, fail_first, []
        self.events = self

    async def check_many(self, events, external_session_id):
        self.calls.append(len(events))
        if self.fail_first:
            self.fail_first = False
            raise _FakeWC.APIStatusError(429)
        results = []
        for e in events:
            flagged = "FLAG" in (e.content or "")
            results.append(SimpleNamespace(event_id=e.event_id, status="completed", flagged=flagged,
                                           policies={self.policy_id: SimpleNamespace(flagged=flagged, name="p")}))
        return SimpleNamespace(results=results)


def _fake_clock_limiter(rate: float) -> audit.RecordingLimiter:
    now = [0.0]

    async def sleep(dt):
        now[0] += max(0.0, dt)

    return audit.RecordingLimiter(rate, clock=lambda: now[0], sleep=sleep)


def test_audit_sample_is_stratified_and_deterministic():
    scenes = audit.load_scenes(REPO / audit.DEFAULT_SCENES)
    ids = set(scenes)
    a = audit.stratified_sample(scenes, ids, 20, 42)
    assert a == audit.stratified_sample(scenes, ids, 20, 42) and len(set(a)) == 60
    assert [scenes[i].source_lang for i in a] == ["ko"] * 20 + ["zh"] * 20 + ["ja"] * 20


def test_audit_limiter_never_exceeds_rate_on_release_times():
    limiter = _fake_clock_limiter(3.5)

    async def go():
        for _ in range(40):
            await limiter.wait(3)

    asyncio.run(go())
    assert limiter.max_events_in_window() <= 3.5


def test_audit_run_checks_verdicts_retries_and_coverage():
    scenes = audit.load_scenes(REPO / audit.DEFAULT_SCENES)
    sid = sorted(scenes)[0]
    jobs = [audit.Job("A", sid, scenes[sid].source_lang, '{"ok": 1}'),
            audit.Job("A", sid, scenes[sid].source_lang, "FLAG me"),
            audit.Job("B", sid, scenes[sid].source_lang, "")]
    stats = {"requests": 0, "events_sent": 0, "retries": 0}
    limiter = _fake_clock_limiter(3.5)
    client = _FakeClient("pol")
    out = asyncio.run(audit.run_checks(jobs, scenes, client=client, wc=_FakeWC, policy_id="pol", limiter=limiter,
                                       max_retries=2, timeout=5, stats=stats, progress=False))
    assert [o.flagged for o in out] == [False, True, None] and out[2].empty
    assert stats == {"requests": 3, "events_sent": 9, "retries": 1} and client.calls == [3, 3, 3]
    models = audit.summarize(out, ["A", "B"])
    assert models["A"]["coverage"] == 1.0 and models["A"]["flag_rate"] == 0.5
    assert models["B"]["empty_answers"] == 1 and models["B"]["pass_rate_counting_empty_as_fail"] == 0.0
    assert audit.verdict(SimpleNamespace(status="completed", flagged=False, policies={}), "pol")[0] is None


def test_audit_refuses_unsafe_rates():
    with pytest.raises(SystemExit):
        audit.parse_args(["--events-per-sec", "4.5"])
    assert audit.parse_args(["--events-per-sec", "4.0"]).events_per_sec == 4.0


@pytest.mark.skipif(not (REPO / "data" / "wc_audit_report.json").is_file(), reason="live audit not run yet")
def test_saved_live_audit_report_is_complete_and_paced():
    report = json.loads((REPO / "data" / "wc_audit_report.json").read_text())
    assert report["coverage"]["ok"] and report["coverage"]["min_observed"] == 1.0
    assert report["rate_limit"]["max_events_in_any_1s_window"] <= 4
    assert report["rate_limit"]["configured_events_per_sec"] <= 3.5
    assert report["sample"]["n_scenes"] == 60 and set(report["sample"]["languages"].values()) == {20}
    assert report["progression"]["order"] == ["Base", "R2 SFT", "R2 Det-GRPO", "R2 WC-GRPO"]
    text = json.dumps(report)
    env = audit.read_env_file(REPO / ".env")
    for var in ("WHITECIRCLE_API_KEY", "WHITECIRCLE_ENV_ID", "WHITECIRCLE_POLICY_ID_R2"):
        secret = env.get(var, "").strip()
        assert not secret or secret not in text, f"{var} leaked into the report"
    assert len(report["policy"]["policy_id_prefix"]) == 8
