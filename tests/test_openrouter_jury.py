"""Offline tests for the blind OpenRouter localization jury (no network: HTTP is faked)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import openrouter_blind_judge as oj

SECRET = "-".join(["sk", "or", "v1", "TESTSECRET", "0123456789abcdef"])
JUDGES = ["anthropic/judge-x", "google/judge-y", "openai/judge-z"]


def scene_row(scene_id: str, lang: str) -> dict:
    return {
        "scene_id": scene_id, "episode_id": "pc_ep01", "page_num": 1, "source_lang": lang, "target_lang": "en",
        "source": "peppercarrot", "license": "CC-BY-4.0", "attribution": "test", "split": "eval",
        "glossary_seed": {"후추": "Pepper"},
        "characters": [{"id": "pepper", "name_src": "후추", "name_en": "Pepper", "speech_style": "casual"}],
        "bubbles": [{"id": "b01", "order": 1, "text_src": f"안녕 {scene_id}!", "char_budget": 20, "speaker": "pepper",
                     "reference_en": "REFERENCE-ONLY"}],
        "sfx": [{"id": "s01", "order": 1, "text_src": "쾅", "char_budget": 8}],
    }


def answer(scene_id: str, line: str) -> str:
    return json.dumps({"scene_id": scene_id, "translations": [{"id": "b01", "text_en": line}],
                       "sfx_translations": [{"id": "s01", "text_en": "BOOM"}], "glossary_updates": {}})


@pytest.fixture
def workspace(tmp_path: Path) -> dict:
    ids = [f"sc_{lang}_{i}" for lang in oj.LANGUAGES for i in range(3)]
    langs = {sid: sid.split("_")[1] for sid in ids}
    scenes = tmp_path / "scenes.jsonl"
    scenes.write_text("\n".join(json.dumps(scene_row(s, langs[s])) for s in ids) + "\n", encoding="utf-8")
    # Report A answers well ("GOOD"), report B weakly; one A answer is empty to exercise empty handling.
    rep_a = {"model": "/outputs/comicloc-r2-grpo-wc-step40-merged", "samples": {"42": [
        {"scene_id": s, "final_text": None if s == ids[0] else answer(s, "GOOD line Qwen3-4B-Instruct-2507")}
        for s in ids]}}
    rep_b = {"model": "Qwen/Qwen3-4B-Instruct-2507", "samples": {"42": [
        {"scene_id": s, "final_text": answer(s, "meh line")} for s in ids]}}
    a_path, b_path = tmp_path / "r2_wc_step40.json", tmp_path / "base.json"
    a_path.write_text(json.dumps(rep_a), encoding="utf-8")
    b_path.write_text(json.dumps(rep_b), encoding="utf-8")
    env = tmp_path / "test.env"
    env.write_text(f"OPENROUTER_API_KEY={SECRET}\nOTHER_TOKEN=hf_othersecretvalue123\n", encoding="utf-8")
    return {"tmp": tmp_path, "ids": ids, "scenes": scenes, "a": a_path, "b": b_path, "env": env}


def base_argv(ws: dict, *extra: str) -> list[str]:
    argv = ["--pair", f"R2_WC={ws['a']}::Base={ws['b']}", "--scenes", str(ws["scenes"]), "--per-language", "3",
            "--align-with", "", "--env-file", str(ws["env"]), "--cache-dir", str(ws["tmp"] / "cache"),
            "--out", str(ws["tmp"] / "jury.json")]
    for judge in JUDGES:
        argv += ["--judge", judge]
    return argv + list(extra)


class FakeOpenRouter:
    """Judges by content: a block holding "GOOD" beats a plain answer, which beats an empty one."""

    def __init__(self, fail_first: int = 0, status: int = 429):
        self.calls: list[dict] = []
        self.headers: list[dict] = []
        self.fail_first = fail_first
        self.status = status

    def post(self, url, headers, payload, timeout):
        self.calls.append(payload)
        self.headers.append(headers)
        if len(self.calls) <= self.fail_first:
            return self.status, {"error": {"code": self.status}}
        prompt = payload["messages"][1]["content"]
        c1 = prompt.split("=== Candidate 1 ===")[1].split("=== Candidate 2 ===")[0]
        c2 = prompt.split("=== Candidate 2 ===")[1]
        def quality(block: str) -> int:
            return 2 if "GOOD" in block else 0 if "(empty" in block else 1

        q1, q2 = quality(c1), quality(c2)
        winner = "candidate_1" if q1 > q2 else "candidate_2" if q2 > q1 else "tie"
        good, bad = {c: 5 for c in oj.CRITERIA}, {c: 2 for c in oj.CRITERIA}
        reply = {"candidate_1": good if winner == "candidate_1" else bad,
                 "candidate_2": good if winner == "candidate_2" else bad,
                 "winner": winner, "justification": "One is better."}
        return 200, {"model": payload["model"], "provider": "Fake",
                     "choices": [{"message": {"content": json.dumps(reply)}}],
                     "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.001}}

    def get(self, url, timeout):
        return {"data": [{"id": j, "name": j, "context_length": 1000,
                          "pricing": {"prompt": "0.000001", "completion": "0.000002"}} for j in JUDGES]}


@pytest.fixture
def fake(monkeypatch) -> FakeOpenRouter:
    f = FakeOpenRouter()
    monkeypatch.setattr(oj, "HTTP_POST", f.post)
    monkeypatch.setattr(oj, "HTTP_GET", f.get)
    return f


# --- blinding ------------------------------------------------------------------------------------------------------


def test_prompts_carry_no_labels_models_or_paths(workspace):
    reports = [oj.load_report("R2_WC", str(workspace["a"]), 42), oj.load_report("Base", str(workspace["b"]), 42)]
    scenes = oj.load_scenes(workspace["scenes"])
    terms = oj.forbidden_terms(reports)
    tasks = oj.plan_tasks([tuple(reports)], scenes, workspace["ids"], JUDGES, 42, terms)
    assert len(tasks) == len(workspace["ids"]) * len(JUDGES)
    banned = ["R2_WC", "Base", "r2_wc_step40", "Qwen", "Qwen3-4B-Instruct-2507", "comicloc", "grpo", "step40",
              "merged", str(workspace["a"]), str(workspace["b"]), "REFERENCE-ONLY"]
    for task in tasks:
        text = oj.JUDGE_SYSTEM + task.prompt
        for word in banned:
            assert word.lower() not in text.lower(), (word, task.scene_id)
        assert "Candidate 1" in task.prompt and "Candidate 2" in task.prompt
        assert oj.find_leaks(text, terms, plain_words=False) == []
    scene = scenes[workspace["ids"][1]]
    cand_a, cand_b = (oj.make_candidate(r.answers[scene.scene_id]) for r in reports)
    assert oj.check_blind(scene, cand_a, cand_b, terms) == []
    # the model id that appeared inside an answer was redacted, not sent
    assert sum(t.redactions for t in tasks) > 0
    assert any("[redacted]" in t.prompt for t in tasks)


def test_leak_detector_catches_identifiers():
    reports = [oj.Report("R2_WC", "eval_results_r2/r2_wc_step40.json", "/outputs/comicloc-r2-grpo-wc", {}),
               oj.Report("Base", "eval_results/base.json", "Qwen/Qwen3-4B-Instruct-2507", {})]
    terms = oj.forbidden_terms(reports)
    assert oj.find_leaks("Candidate made by R2_WC", terms) == ["R2_WC"]
    assert "Base" in oj.find_leaks("Base model output", terms)
    assert "Base" in oj.find_leaks("the base model", terms)  # our own text: plain-word labels are banned outright
    # candidate dialogue: an ordinary word is not an identity leak, identifiers still are
    assert oj.find_leaks("the base of the tower", terms, plain_words=False) == []
    assert oj.find_leaks("made by R2_WC", terms, plain_words=False) == ["R2_WC"]
    assert oj.find_leaks("from qwen3-4b-instruct-2507", terms)
    assert oj.find_leaks("a grpo checkpoint", terms)


def test_plan_refuses_a_leaking_prompt(workspace, monkeypatch):
    reports = [oj.load_report("R2_WC", str(workspace["a"]), 42), oj.load_report("Base", str(workspace["b"]), 42)]
    monkeypatch.setattr(oj, "JUDGE_SYSTEM", oj.JUDGE_SYSTEM + " Candidate A is R2_WC.")
    with pytest.raises(RuntimeError, match="blinding failure"):
        oj.plan_tasks([tuple(reports)], oj.load_scenes(workspace["scenes"]), workspace["ids"], JUDGES, 42,
                      oj.forbidden_terms(reports))


def test_empty_and_unparseable_candidates_are_shown_transparently(workspace):
    scene = oj.load_scenes(workspace["scenes"])[workspace["ids"][0]]
    assert oj.make_candidate("").status == "empty"
    assert oj.make_candidate("<tool_call>{oops").status == "unparseable"
    assert oj.make_candidate("```json\n" + answer("x", "hi") + "\n```").status == "recovered"
    assert oj.make_candidate(answer("x", "hi")).valid
    text, _ = oj.render_candidate(scene, oj.make_candidate(""), [])
    assert text.startswith("(empty")
    text, _ = oj.render_candidate(scene, oj.make_candidate("<tool_call>{oops"), [])
    assert "raw output shown" in text and "<tool_call>{oops" in text
    text, _ = oj.render_candidate(scene, oj.Candidate("valid", {"b01": "Hi!"}), [])
    assert "[b01] (3/20 chars) Hi!" in text and "[s01] (missing)" in text


# --- position debiasing ----------------------------------------------------------------------------------------------


def test_position_flip_is_deterministic_and_balanced():
    ids = [f"scene_{i}" for i in range(400)]
    flips = [oj.position_flip(42, s, "google/judge-y") for s in ids]
    assert flips == [oj.position_flip(42, s, "google/judge-y") for s in ids]
    assert 150 < sum(flips) < 250
    assert flips != [oj.position_flip(42, s, "openai/judge-z") for s in ids]  # per judge
    assert flips != [oj.position_flip(7, s, "google/judge-y") for s in ids]  # per seed


def test_unswap_maps_positions_back_to_reports():
    assert oj.unswap("candidate_1", flipped=False) == "a"
    assert oj.unswap("candidate_2", flipped=False) == "b"
    assert oj.unswap("candidate_1", flipped=True) == "b"
    assert oj.unswap("candidate_2", flipped=True) == "a"
    assert oj.unswap("tie", flipped=True) == "tie"


def test_end_to_end_unswap_recovers_true_winner(workspace, fake):
    assert oj.main(base_argv(workspace)) == 0
    report = json.loads((workspace["tmp"] / "jury.json").read_text(encoding="utf-8"))
    pair = report["pairs"][0]
    judgments = pair["judgments"]
    assert len(judgments) == 9 * 3
    assert {j["flipped"] for j in judgments} == {True, False}  # both positions were exercised
    empty_id = workspace["ids"][0]
    for j in judgments:
        # A holds "GOOD" everywhere except the empty scene, where B is the only real answer
        assert j["winner"] == ("b" if j["scene_id"] == empty_id else "a")
        if j["scene_id"] != empty_id:
            assert j["scores_a"]["natural_dialogue"] == 5 and j["scores_b"]["natural_dialogue"] == 2
        assert j["winner_shown"] == ("candidate_1" if (j["winner"] == "a") != j["flipped"] else "candidate_2")
    maj = pair["majority_vote"]
    assert maj["all_scenes"]["a_wins"] == 8 and maj["all_scenes"]["b_wins"] == 1
    assert maj["valid_only"]["n"] == 8 and maj["valid_only"]["a_win_rate"] == 1.0
    assert pair["empty_handling"]["n_empty_auto_loss_scenes"] == 1
    assert pair["empty_handling"]["majority_agrees_with_empty_auto_loss"] == 1
    assert pair["agreement"]["all_scenes"]["fleiss_kappa"] == 1.0
    assert all(p["agreement"] == 1.0 for p in pair["agreement"]["all_scenes"]["pairwise"].values())
    assert report["usage"]["cost_usd_this_run"] == pytest.approx(0.027)
    assert report["sample"]["languages"] == {"ko": 3, "zh": 3, "ja": 3}
    # names appear in the report, never in what the judges saw
    for payload in fake.calls:
        assert "R2_WC" not in json.dumps(payload) and "Base" not in json.dumps(payload)


# --- statistics ------------------------------------------------------------------------------------------------------


def test_fleiss_kappa_matches_reference_example():
    # Fleiss (1971) worked example as given on Wikipedia: 10 subjects, 14 raters, 5 categories -> kappa 0.210.
    table = [[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
             [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]]
    assert oj.fleiss_kappa(table) == pytest.approx(0.210, abs=5e-4)
    assert oj.fleiss_kappa([[3, 0, 0], [0, 3, 0], [0, 0, 3]]) == 1.0
    assert oj.fleiss_kappa([[3, 0, 0], [3, 0, 0]]) == 1.0  # one category only: perfect agreement
    with pytest.raises(ValueError):
        oj.fleiss_kappa([[3, 0, 0], [1, 1, 0]])


def test_majority_vote_and_tally():
    assert oj.majority(["a", "a", "b"]) == ("a", False)
    assert oj.majority(["b", "tie", "b"]) == ("b", False)
    assert oj.majority(["a", "b", "tie"]) == ("tie", True)
    assert oj.majority(["a", "b"]) == ("tie", True)
    assert oj.majority(["a"]) == ("a", False)
    t = oj.tally(["a", "a", "tie", "b"])
    assert (t["a_wins"], t["ties"], t["b_wins"], t["n"]) == (2, 1, 1, 4)
    assert t["a_win_rate"] == 0.5 and t["tie_rate"] == 0.25 and t["b_win_rate"] == 0.25 and t["a_score"] == 0.625


def test_agreement_pairwise_and_kappa():
    by_scene = {"s1": {"x": "a", "y": "a", "z": "a"}, "s2": {"x": "a", "y": "b", "z": "b"},
                "s3": {"x": "tie", "y": "tie", "z": "b"}, "s4": {"x": "b", "y": "b"}}
    out = oj.agreement(by_scene, ["x", "y", "z"])
    assert out["pairwise"]["x | y"] == {"n": 4, "agreement": 0.75}
    assert out["pairwise"]["y | z"] == {"n": 3, "agreement": 0.6667}
    assert out["n_scenes_all_judges"] == 3
    assert out["fleiss_kappa"] == oj.fleiss_kappa([[3, 0, 0], [1, 0, 2], [0, 2, 1]])


def test_parse_judgment_validates_and_tolerates_fences():
    good = {"candidate_1": {c: 4 for c in oj.CRITERIA}, "candidate_2": {c: "3" for c in oj.CRITERIA},
            "winner": "Candidate 1", "justification": "Better."}
    parsed = oj.parse_judgment("```json\n" + json.dumps(good) + "\n```")
    assert parsed["winner"] == "candidate_1" and parsed["candidate_2"]["natural_dialogue"] == 3
    for bad in ({**good, "winner": "both"}, {**good, "candidate_1": {**good["candidate_1"], "natural_dialogue": 9}},
                {k: v for k, v in good.items() if k != "candidate_2"}):
        with pytest.raises(ValueError):
            oj.parse_judgment(json.dumps(bad))


# --- client: retries, cache, budget ----------------------------------------------------------------------------------


def jury(tmp_path: Path, **kw) -> oj.OpenRouterJury:
    opts = {"cache_dir": tmp_path / "cache", "max_cost_usd": 1.0, "max_retries": 3, "timeout": 5, "max_tokens": 100,
            "reasoning_effort": "low", "sleep": lambda s: None}
    return oj.OpenRouterJury(SECRET, **{**opts, **kw})


PROMPT = "=== Candidate 1 ===\nGOOD\n\n=== Candidate 2 ===\nmeh"


def test_retries_with_backoff_then_caches(tmp_path, monkeypatch):
    fake = FakeOpenRouter(fail_first=2, status=429)
    monkeypatch.setattr(oj, "HTTP_POST", fake.post)
    sleeps: list[float] = []
    j = jury(tmp_path, sleep=sleeps.append)
    judgment, result, attempts = j.judge("openai/judge-z", PROMPT)
    assert judgment["winner"] == "candidate_1" and attempts == 3 and not result.cached
    assert len(sleeps) == 2 and sleeps[1] > sleeps[0]  # exponential
    assert j.stats["retries"] == 2 and j.spent_usd == pytest.approx(0.001)
    n = len(fake.calls)
    judgment2, result2, _ = jury(tmp_path).judge("openai/judge-z", PROMPT)
    assert result2.cached and len(fake.calls) == n and judgment2 == judgment
    assert all(SECRET not in p.read_text() for p in (tmp_path / "cache").iterdir())


def test_non_retryable_status_raises(tmp_path, monkeypatch):
    fake = FakeOpenRouter(fail_first=5, status=401)
    monkeypatch.setattr(oj, "HTTP_POST", fake.post)
    with pytest.raises(oj.HTTPStatusError):
        jury(tmp_path).judge("openai/judge-z", PROMPT)
    assert len(fake.calls) == 1


def test_spend_ceiling_stops_new_calls(tmp_path, monkeypatch):
    fake = FakeOpenRouter()
    monkeypatch.setattr(oj, "HTTP_POST", fake.post)
    j = jury(tmp_path, max_cost_usd=0.0015, cache_dir=None)
    j.judge("openai/judge-z", PROMPT)
    j.judge("openai/judge-z", PROMPT + " ")
    with pytest.raises(oj.BudgetExceeded):
        j.judge("openai/judge-z", PROMPT + "  ")
    assert len(fake.calls) == 2


def test_cost_ceiling_cli_cap():
    with pytest.raises(SystemExit):
        oj.parse_args(["--max-cost-usd", "7"])


# --- dry run and secrets ---------------------------------------------------------------------------------------------


def test_dry_run_makes_no_network_calls(workspace, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("network call during --dry-run")

    monkeypatch.setattr(oj, "HTTP_POST", boom)
    monkeypatch.setattr(oj, "HTTP_GET", boom)
    assert oj.main(base_argv(workspace, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "27 judge calls" in out and "=== Candidate 1 ===" in out
    assert SECRET not in out
    assert not (workspace["tmp"] / "jury.json").exists()


def test_live_path_never_writes_the_key(workspace, fake, capsys):
    assert oj.main(base_argv(workspace)) == 0
    text = (workspace["tmp"] / "jury.json").read_text(encoding="utf-8")
    assert SECRET not in text and "hf_othersecretvalue123" not in text
    assert SECRET not in capsys.readouterr().out
    assert all(h["Authorization"] == f"Bearer {SECRET}" for h in fake.headers)  # sent only as the auth header
    assert all(SECRET not in json.dumps(p) for p in fake.calls)


def test_report_guard_refuses_secret_values():
    with pytest.raises(RuntimeError):
        oj.assert_no_secrets(f'{{"note": "{SECRET}"}}', [SECRET])
    oj.assert_no_secrets('{"ok": 1}', [SECRET, "short"])


def test_saved_jury_report_contains_no_env_values():
    report = ROOT / "data" / "openrouter_jury_r2.json"
    env = ROOT / ".env"
    if not report.is_file() or not env.is_file():
        pytest.skip("live report or .env not present")
    text = report.read_text(encoding="utf-8")
    values = [v for v in oj.read_env_file(env).values() if len(v) >= 8]
    assert values, "expected secrets in .env to check against"
    leaked = [i for i, v in enumerate(values) if v in text]
    assert leaked == [], f"{len(leaked)} .env value(s) appear in the jury report"
    assert not re.search(r"sk-or-v1-[0-9a-f]{16,}", text)
    data = json.loads(text)
    assert data["sample"]["aligned"] is True and data["sample"]["n_scenes"] == 60
    assert data["usage"]["cost_usd_recorded"] <= oj.HARD_COST_CEILING_USD
