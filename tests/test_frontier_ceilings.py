"""Offline tests for the OpenRouter frontier ceiling benchmark (no network: HTTP is faked)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_frontier_ceilings as fc

from comicloc.eval.backends import OpenAICompatBackend
from comicloc.eval.harness import run_conversations
from comicloc.eval.run_eval import evaluate
from comicloc.schema import ComicScene

SECRET = "-".join(["sk", "or", "v1", "TESTSECRET", "0123456789abcdef"])  # noqa: FLY002 - no literal key
MODEL = "anthropic/test-model"
PRICING = {MODEL: (1e-6, 2e-6), "google/test-gemini": (1e-6, 2e-6)}
GENERATED = [*fc.OUTPUTS.values(), fc.SUMMARY_FILE]


def ok_body(content: str = "hi", cost: float = 0.01, tool_calls: list | None = None) -> dict:
    msg: dict = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {"model": MODEL, "provider": "Fake", "choices": [{"message": msg, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": cost,
                      "prompt_tokens_details": {"cached_tokens": 40}}}


def payload(text: str = "hello") -> dict:
    return {"model": MODEL, "messages": [{"role": "user", "content": text}], "max_tokens": 64}


def client(tmp_path: Path, *, cap: float = 8.0, ledger: fc.Ledger | None = None, sleeps: list | None = None,
           **kw) -> fc.OpenRouterClient:
    sleeps = [] if sleeps is None else sleeps
    return fc.OpenRouterClient(SECRET, ledger=ledger or fc.Ledger(tmp_path / "ledger.json"), cache_dir=tmp_path,
                               cap_usd=cap, pricing=PRICING, sleep=sleeps.append, **kw)


@pytest.fixture
def fake_http(monkeypatch):
    """Scripted ``HTTP_POST``: pops ``(status, body)`` replies in order and records every request."""
    state: dict = {"replies": [], "requests": []}

    def post(url, headers, body, timeout):
        state["requests"].append({"url": url, "headers": headers, "body": body})
        if not state["replies"]:
            raise AssertionError("unexpected HTTP call")
        return state["replies"].pop(0)

    monkeypatch.setattr(fc, "HTTP_POST", post)
    monkeypatch.setattr(fc, "HTTP_GET", lambda url, timeout: (_ for _ in ()).throw(AssertionError("no GET")))
    return state


# --- retry / backoff ------------------------------------------------------------------------------------------------


def test_backoff_is_exponential_and_capped():
    waits = [fc.backoff_seconds(a) for a in range(8)]
    for a, w in enumerate(waits):
        base = min(60.0, 2.0 * 2 ** a)
        assert base <= w < base + 1.0
    assert waits[0] < waits[1] < waits[2] < waits[3]
    assert waits[-1] < 61.0


def test_retries_429_and_5xx_with_backoff_then_caches(tmp_path, fake_http):
    sleeps: list[float] = []
    c = client(tmp_path, sleeps=sleeps)
    fake_http["replies"] = [(429, {"error": {"code": 429, "message": "rate limited"}}),
                            (502, None),
                            (200, {"error": {"code": 503, "message": "upstream overloaded"}}),
                            (200, ok_body("done"))]
    body, cached = c.chat(payload())
    assert body["choices"][0]["message"]["content"] == "done" and cached is False
    assert len(fake_http["requests"]) == 4 and c.stats["retries"] == 3
    assert len(sleeps) == 3 and sleeps[0] < sleeps[1] < sleeps[2] and sleeps[0] >= 2.0
    # The key travels only in the Authorization header, never in the payload.
    assert SECRET not in json.dumps(fake_http["requests"][0]["body"])
    # A replay of the same payload is served from the disk cache: no request, no charge.
    body2, cached2 = c.chat(payload())
    assert cached2 is True and body2 == body and len(fake_http["requests"]) == 4
    assert c.ledger.total() == pytest.approx(0.01)
    # A fresh client over the same cache directory also replays for free.
    c2 = client(tmp_path)
    assert c2.chat(payload())[1] is True and len(fake_http["requests"]) == 4


def test_non_retryable_error_raises_immediately(tmp_path, fake_http):
    sleeps: list[float] = []
    c = client(tmp_path, sleeps=sleeps)
    fake_http["replies"] = [(400, {"error": {"code": 400, "message": "bad request"}})]
    with pytest.raises(fc.HTTPStatusError) as exc:
        c.chat(payload())
    assert exc.value.status == 400 and not sleeps and len(fake_http["requests"]) == 1


def test_retries_exhausted_raises_last_error(tmp_path, fake_http):
    c = client(tmp_path, max_retries=2)
    fake_http["replies"] = [(429, None)] * 3
    with pytest.raises(fc.HTTPStatusError):
        c.chat(payload())
    assert len(fake_http["requests"]) == 3


# --- budget cap -----------------------------------------------------------------------------------------------------


def test_budget_cap_refuses_before_sending(tmp_path, fake_http):
    ledger = fc.Ledger(tmp_path / "ledger.json")
    ledger.record({"model": MODEL, "cost_usd": 7.99999, "key": "x"})
    c = client(tmp_path, cap=8.0, ledger=ledger)
    fake_http["replies"] = [(200, ok_body())]
    with pytest.raises(fc.BudgetExceeded):
        c.chat(payload())
    assert fake_http["requests"] == []  # nothing was sent


def test_budget_cap_holds_across_calls_and_processes(tmp_path, fake_http):
    worst = client(tmp_path).worst_case_usd(payload("a"))
    cap = 0.5 + worst / 2  # room for the first call's reservation, not for a second after $0.5 is billed
    c = client(tmp_path, cap=cap)
    fake_http["replies"] = [(200, ok_body("one", cost=0.5)), (200, ok_body("two", cost=0.5))]
    c.chat(payload("a"))
    with pytest.raises(fc.BudgetExceeded):
        c.chat(payload("b"))
    assert len(fake_http["requests"]) == 1
    # A new process reads the persisted ledger and is refused too.
    c2 = client(tmp_path, cap=cap)
    assert c2.ledger.total() == pytest.approx(0.5)
    with pytest.raises(fc.BudgetExceeded):
        c2.chat(payload("b"))
    assert len(fake_http["requests"]) == 1


def test_per_model_cap(tmp_path, fake_http):
    c = client(tmp_path, cap=8.0, model_caps={MODEL: 1e-5})
    fake_http["replies"] = [(200, ok_body())]
    with pytest.raises(fc.BudgetExceeded):
        c.chat(payload())
    assert fake_http["requests"] == []


def test_failed_billed_call_is_still_recorded(tmp_path, fake_http):
    c = client(tmp_path, max_retries=0)
    body = ok_body(cost=0.02)
    body["error"] = {"code": 400, "message": "provider rejected"}
    fake_http["replies"] = [(200, body)]
    with pytest.raises(fc.HTTPStatusError):
        c.chat(payload())
    assert c.ledger.total() == pytest.approx(0.02)


def test_claude_choice_and_size_aware_projection():
    small = {"bubbles": [{}] * 2, "sfx": []}
    big = {"bubbles": [{}] * 6, "sfx": [{}] * 2}
    assert fc.project_full_run(0.3, [small] * 3, [big] * 10) == pytest.approx(0.3 / 6 * 80)
    opus, sonnet = fc.DEFAULT_CLAUDE, fc.CLAUDE_FALLBACKS[0]
    assert fc.choose_claude_model({opus: 4.0, sonnet: 2.0}, gemini_projection=3.0, cap_left=8.0) == opus
    assert fc.choose_claude_model({opus: 6.0, sonnet: 2.4}, gemini_projection=3.1, cap_left=8.0) == sonnet
    # Opus under the $5.50 limit but not affordable next to Gemini within the cap.
    assert fc.choose_claude_model({opus: 5.4, sonnet: 2.4}, gemini_projection=3.1, cap_left=7.7) == sonnet
    assert fc.choose_claude_model({opus: 9.0}, gemini_projection=3.0) is None


# --- harness backend ------------------------------------------------------------------------------------------------


def scene_row(scene_id: str = "sc_ko_1") -> dict:
    return {
        "scene_id": scene_id, "episode_id": "pc_ep01", "page_num": 1, "source_lang": "ko", "target_lang": "en",
        "source": "peppercarrot", "license": "CC-BY-4.0", "attribution": "test", "split": "eval",
        "glossary_seed": {"후추": "Pepper"},
        "characters": [{"id": "pepper", "name_src": "후추", "name_en": "Pepper", "speech_style": "casual"}],
        "bubbles": [{"id": "b01", "order": 1, "text_src": "안녕 후추!", "char_budget": 30, "speaker": "pepper",
                     "reference_en": "Hi Pepper!"}],
        "sfx": [{"id": "s01", "order": 1, "text_src": "쾅", "char_budget": 8, "reference_en": "BOOM"}],
    }


def scripted_model(monkeypatch):
    """A fake OpenRouter model: first turn calls ``check_bubble_fit`` natively, second turn answers."""
    calls: list[dict] = []

    def post(url, headers, body, timeout):
        calls.append(body)
        sid = "sc_ko_1"
        if not any(m["role"] == "tool" for m in body["messages"]):
            tc = [{"id": "x", "type": "function", "function": {
                "name": "check_bubble_fit", "arguments": json.dumps({"bubble_id": "b01", "candidate_text": "Hi Pepper!"})}}]
            reply = ok_body("", cost=0.001, tool_calls=tc)
            reply["choices"][0]["message"]["reasoning_details"] = [{"type": "reasoning.encrypted", "data": "sig"}]
            return 200, reply
        final = {"scene_id": sid, "translations": [{"id": "b01", "text_en": "Hi Pepper!"}],
                 "sfx_translations": [{"id": "s01", "text_en": "BOOM"}], "glossary_updates": {}}
        return 200, ok_body(json.dumps(final), cost=0.002)

    monkeypatch.setattr(fc, "HTTP_POST", post)
    return calls


def test_backend_matches_frozen_evaluate_and_wire(tmp_path, monkeypatch):
    calls = scripted_model(monkeypatch)
    c = client(tmp_path)
    backend = fc.OpenRouterBackend(MODEL, c, concurrency=2)
    scenes = [ComicScene.from_dict(scene_row())]
    convs = run_conversations(backend, scenes, fc.SEED)
    ours, _ = fc.run_metrics(convs)
    assert convs[0].turns == 2 and convs[0].tool_calls == 1 and convs[0].final_text
    assert ours["json_valid_rate"] == 1.0 and ours["answered_rate"] == 1.0
    # The frozen run_eval.evaluate on the same backend (replayed from cache) gives the same numbers.
    n_live = len(calls)
    ref = evaluate(backend, scenes, [fc.SEED], keep_samples=False)["per_seed"][str(fc.SEED)]
    assert len(calls) == n_live  # replay was free
    for k, v in ours.items():
        assert ref[k] == v, k
    first, second = calls[0], calls[1]
    # Frozen sampling + harness parameters on the wire.
    assert (first["temperature"], first["top_p"], first["max_tokens"]) == (0.7, 0.8, 1536)
    assert first["seed"] == fc.SEED * 1000 and second["seed"] == fc.SEED * 1000 + 1
    assert [t["function"]["name"] for t in first["tools"]] == [
        "lookup_glossary", "update_glossary", "check_bubble_fit", "check_continuity"]
    # Anthropic prompt caching marks the system and the newest message; the text is unchanged.
    sys_part = first["messages"][0]["content"][0]
    assert sys_part["cache_control"] == {"type": "ephemeral"} and sys_part["text"] == convs[0].messages[0]["content"]
    assert second["messages"][-1]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert isinstance(second["messages"][1]["content"], str)  # only the newest message is marked
    # reasoning_details come back on the model's own assistant turn; tool arguments travel as JSON strings.
    assistant = next(m for m in second["messages"] if m["role"] == "assistant")
    assert assistant["reasoning_details"][0]["data"] == "sig"
    assert isinstance(assistant["tool_calls"][0]["function"]["arguments"], str)


def test_no_prompt_caching_for_non_anthropic(tmp_path):
    backend = fc.OpenRouterBackend("google/test-gemini", client(tmp_path))
    from comicloc.eval.harness import Conversation, resolve_contract

    conv = Conversation.start(ComicScene.from_dict(scene_row()), resolve_contract("auto"))
    body = backend.payload(conv, 42000)
    assert all(isinstance(m["content"], str) for m in body["messages"])
    assert body["messages"] == OpenAICompatBackend._wire(conv.messages)


def test_reply_text_matches_openai_compat_format():
    msg = {"content": None, "tool_calls": [{"function": {"name": "lookup_glossary", "arguments": '{"terms": []}'}}]}
    assert fc.reply_text(msg) == '\n<tool_call>\n{"name": "lookup_glossary", "arguments": {"terms": []}}\n</tool_call>'
    assert fc.reply_text({"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}) == "ab"


# --- dry run --------------------------------------------------------------------------------------------------------


def test_dry_run_makes_no_network_call_and_reads_no_key(tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("network used in --dry-run")

    monkeypatch.setattr(fc, "HTTP_POST", boom)
    monkeypatch.setattr(fc, "HTTP_GET", boom)
    monkeypatch.setattr(fc, "read_env_file", boom)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    for command in ([], ["pilot"], ["run", "--slot", "claude", "--model", MODEL]):
        assert fc.main([*command, "--dry-run", "--cache-dir", str(tmp_path / "cache")]) == 0
    out = capsys.readouterr().out
    assert "dry run: no network call made" in out and "held-out: 60 scenes" in out
    assert not (tmp_path / "cache").exists()


def test_write_json_refuses_secrets(tmp_path):
    with pytest.raises(RuntimeError):
        fc.write_json(tmp_path / "x.json", {"a": f"leak {SECRET}"}, [SECRET])
    assert not (tmp_path / "x.json").exists()
    fc.write_json(tmp_path / "y.json", {"a": "clean"}, [SECRET])
    assert json.loads((tmp_path / "y.json").read_text())["a"] == "clean"


# --- 60-scene alignment ---------------------------------------------------------------------------------------------


def test_heldout_60_aligns_with_wc_audit_report():
    audit = json.loads((ROOT / fc.ALIGN_FILE).read_text(encoding="utf-8"))["sample"]
    rows, _, full_sha = fc.heldout_rows()
    ids = [r["scene_id"] for r in rows]
    assert ids == audit["scene_ids"] and len(ids) == 60 and full_sha == fc.HELDOUT_FULL_SHA
    assert {lang: sum(r["source_lang"] == lang for r in rows) for lang in fc.LANGUAGES} == {"ko": 20, "zh": 20,
                                                                                            "ja": 20}
    all_rows = fc.load_rows(fc.HELDOUT_FILE)[0]
    assert fc.stratified_sample({r["scene_id"]: ComicScene.from_dict(r) for r in all_rows}, 20, 42) == ids
    fresh, fresh_sha = fc.fresh_rows()
    assert len(fresh) == 25 and fresh_sha == fc.FRESH_SHA
    assert fc.pilot_ids(ids) == [ids[0], ids[20], ids[40]]


def test_heldout_rows_fails_closed_on_drift(tmp_path):
    bad = tmp_path / "eval.jsonl"
    bad.write_text((ROOT / fc.HELDOUT_FILE).read_text(encoding="utf-8").replace("Pepper", "Peppr", 1), encoding="utf-8")
    with pytest.raises(ValueError):
        fc.heldout_rows(eval_file=bad)


def test_local_reports_rescore_on_the_60_matches_saved_scores():
    rows, subset_sha, full_sha = fc.heldout_rows()
    scenes = {r["scene_id"]: ComicScene.from_dict(r) for r in rows}
    report = json.loads((ROOT / "eval_results_r2/r2_wc_step40.json").read_text(encoding="utf-8"))
    metrics, prov = fc.split_metrics(report, scenes, [r["scene_id"] for r in rows], subset_sha, full_sha)
    assert prov == {"rescored_from_saved_answers": True, "matches_saved_scene_scores": True}
    assert metrics["n_scenes"] == 60 and 0 < metrics["comicloc_score"] < 1 and metrics["tool_error_rate"] is None


@pytest.mark.parametrize("slot", ["claude", "gemini"])
def test_generated_frontier_reports_use_exact_scene_sets(slot):
    h_path, f_path = ROOT / fc.OUTPUTS[(slot, "heldout60")], ROOT / fc.OUTPUTS[(slot, "fresh25")]
    if not h_path.is_file() or not f_path.is_file():
        pytest.skip("live run output not generated yet")
    rows, subset_sha, full_sha = fc.heldout_rows()
    h, f = json.loads(h_path.read_text(encoding="utf-8")), json.loads(f_path.read_text(encoding="utf-8"))
    assert h["scene_ids"] == [r["scene_id"] for r in rows]
    assert h["eval_sha256"] == subset_sha and h["source_eval_sha256"] == full_sha
    assert [s["scene_id"] for s in h["samples"]["42"]] == h["scene_ids"]
    assert f["eval_sha256"] == fc.FRESH_SHA and f["n_scenes"] == 25
    for rep in (h, f):
        assert rep["seeds"] == [42] and rep["keyless"] is False and rep["diagnostic_only"] is True
        assert rep["generation"] == {"temperature": 0.7, "top_p": 0.8, "max_new_tokens": 1536, "max_turns": 8}
        assert rep["harness_contract"] == "comicloc.env"


# --- secret leakage -------------------------------------------------------------------------------------------------


def test_generated_jsons_contain_no_env_secret():
    secrets = [v for v in fc.read_env_file(ROOT / ".env").values() if len(v) >= 8]
    present = [p for p in GENERATED if (ROOT / p).is_file()]
    if not secrets or not present:
        pytest.skip("no .env values or no generated files to scan")
    for rel in present:
        text = (ROOT / rel).read_text(encoding="utf-8")
        leaked = [i for i, v in enumerate(secrets) if v in text]
        assert not leaked, f"{rel} contains .env value #{leaked}"  # index only: never print a secret
    cache = fc.DEFAULT_CACHE
    for path in [cache / "ledger.json", cache / "pilot.json"]:
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            assert not any(v in text for v in secrets), f"{path.name} contains a .env value"


def test_summary_is_apples_to_apples():
    path = ROOT / fc.SUMMARY_FILE
    if not path.is_file():
        pytest.skip("summary not generated yet")
    s = json.loads(path.read_text(encoding="utf-8"))
    assert s["diagnostic_only"] is True and s["keyless"] is False
    rows, subset_sha, _ = fc.heldout_rows()
    assert s["splits"]["heldout60"]["eval_sha256"] == subset_sha
    assert s["splits"]["heldout60"]["scene_ids"] == [r["scene_id"] for r in rows]
    assert s["splits"]["fresh25"]["eval_sha256"] == fc.FRESH_SHA
    assert len(s["models"]) == 5
    for m in s["models"]:
        for split, n in (("heldout60", 60), ("fresh25", 25)):
            for k in fc.SUMMARY_METRICS:
                assert k in m[split]
        if m["via_openrouter"]:
            assert m["openrouter"]["billed_usd_total"] > 0 and m["diagnostic_only"] is True
    assert s["openrouter_spend"]["billed_usd_total"] <= fc.TOTAL_CAP_USD
