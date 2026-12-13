"""Configs, manifest and launch tooling against the Halo checkout's real schemas.

    uv run --no-project --python 3.12 --with pyyaml --with pytest pytest tests/test_configs.py -q

Needs the Halo checkout at ../halo-competition (or HALO_CHECKOUT). Nothing here imports Halo, torch or a network.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import provision_whitecircle_policy as wcprov
import train_comicloc_env_grpo as train_grpo
import verify_submission as vs

HALO = Path(os.environ.get("HALO_CHECKOUT", vs.DEFAULT_HALO_ROOT)).resolve()
TRAINING_CONFIGS = sorted(vs.CONFIG_ENTRYPOINTS)
pytestmark = pytest.mark.skipif(not (HALO / "halo").is_dir(), reason=f"Halo checkout not found at {HALO}")


@pytest.fixture(scope="module")
def schemas() -> dict[str, vs.EntrypointSchema]:
    index = vs.index_halo_classes(HALO)
    return {ep: vs.load_entrypoint_schema(HALO, ep, index) for ep in vs.ENTRYPOINTS}


def load(name: str) -> dict:
    return yaml.safe_load((REPO / "configs" / name).read_text())


def errors_for(config: dict, name: str, tmp_path: Path) -> list[str]:
    """Run the config check on a copy of the repo's configs with `name` replaced by `config`."""
    shutil.copytree(REPO / "configs", tmp_path / "configs")
    (tmp_path / "configs" / name).write_text(yaml.safe_dump(config, sort_keys=False))
    report = vs.Report()
    vs.check_configs(tmp_path, HALO, report)
    return report.errors


# --- Halo schema extraction ----------------------------------------------------------------------------------------


def test_entrypoints_parse_the_dataclasses_halo_declares(schemas):
    assert schemas["sft"].classes == ["SFTScriptArguments", "SFTConfig", "ModelArguments", "ParallelismArguments"]
    env = schemas["grpo/environmental"]
    assert env.classes[:3] == ["EnvironmentalGRPOScriptArguments", "EnvironmentConfig", "AsyncRolloutConfig"]
    # Fields read from source, through inheritance across modules.
    assert {"environment_type", "rewards", "max_turns", "environment_kwargs"} <= env.halo_fields
    assert {"rollout_server_url", "rollout_temperature", "rollout_max_tokens", "enable_prefetch"} <= env.halo_fields
    assert {"context_fields", "prompt_field", "max_prompt_length", "dataset", "test_size"} <= env.halo_fields
    assert {"conversation_field", "assistant_message_template", "dataset"} <= schemas["sft"].halo_fields
    assert {"SFTConfig", "GRPOConfig"} & (schemas["sft"].external_classes | env.external_classes)


def test_reward_term_fields_come_from_halo_terms():
    terms = vs.reward_term_fields(HALO)
    assert {"environment", "whitecircle", "judge", "reward_model"} <= set(terms)
    assert {"environment_id", "policies", "checklist", "region", "view", "max_concurrency", "on_error", "name",
            "weight", "exponent", "source"} <= terms["whitecircle"]


# --- Our configs ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(p.name for p in (REPO / "configs").glob("*.yaml")))
def test_every_config_parses(name):
    assert isinstance(load(name), dict)


@pytest.mark.parametrize("name", TRAINING_CONFIGS)
def test_every_key_is_declared_for_its_entrypoint(name, schemas):
    schema = schemas[vs.CONFIG_ENTRYPOINTS[name]]
    undeclared = [key for key in load(name) if schema.source_of(key) is None]
    assert undeclared == []


@pytest.mark.parametrize("name", TRAINING_CONFIGS)
def test_an_undeclared_key_is_caught(name, tmp_path):
    config = load(name)
    config["learning_rate_typo"] = 1.0e-5
    assert any("learning_rate_typo" in e for e in errors_for(config, name, tmp_path))


def test_an_undeclared_reward_term_key_is_caught(tmp_path):
    config = load("grpo_env_qwen3_4b_whitecircle.yaml")
    config["rewards"][1]["environment"] = "typo"
    assert any("undeclared keys ['environment']" in e for e in errors_for(config, "grpo_env_qwen3_4b_whitecircle.yaml",
                                                                         tmp_path))


def test_config_values_fit_the_plan():
    sft = load("sft_qwen3_4b_lora.yaml")
    det = load("grpo_env_qwen3_4b_det.yaml")
    wc = load("grpo_env_qwen3_4b_whitecircle.yaml")
    for cfg in (sft, det, wc):
        assert cfg["model_name_or_path"] == "Qwen/Qwen3-4B-Instruct-2507"
        assert cfg["report_to"] == "none"
        assert cfg["use_peft"] is True
    assert sft["num_train_epochs"] <= 1.0 and sft["learning_rate"] <= 1e-4
    assert sft["tools_field"] == "tools"
    for cfg, dataset in ((sft, "HF_NAMESPACE/comicloc-sft"), (det, "HF_NAMESPACE/comicloc-grpo"), (wc, "HF_NAMESPACE/comicloc-grpo")):
        assert cfg["dataset"] == [dataset]
        assert "test_size" not in cfg  # the frozen whole-episode validation split is used instead
    assert det["environment_type"] == wc["environment_type"] == "comicloc"
    assert det["context_fields"] == ["scene"]
    assert det["rewards"] == [{"source": "environment"}]
    (term,) = [t for t in wc["rewards"] if t["source"] == "whitecircle"]
    assert term["view"] == "full" and term["environment_id"] == "WHITECIRCLE_ENV_ID"
    assert term["max_concurrency"] == 1
    assert term["policies"] == ["WHITECIRCLE_POLICY_ID"]


def test_det_and_whitecircle_runs_differ_only_in_rewards_and_output(tmp_path):
    det, wc = load("grpo_env_qwen3_4b_det.yaml"), load("grpo_env_qwen3_4b_whitecircle.yaml")
    assert {k for k in set(det) | set(wc) if det.get(k) != wc.get(k)} == {"rewards", "output_dir"}
    drifted = copy.deepcopy(wc)
    drifted["learning_rate"] = 2.0e-5
    assert any("differ outside" in e for e in errors_for(drifted, "grpo_env_qwen3_4b_whitecircle.yaml", tmp_path))


def test_policy_spec_matches_the_env_module_and_the_term():
    spec = load("whitecircle_policy.yaml")
    report = vs.Report()
    vs._check_policy_spec(spec, load("grpo_env_qwen3_4b_whitecircle.yaml"), report)
    assert report.errors == []
    drifted = copy.deepcopy(spec)
    next(iter(drifted["sets"].values()))[0]["flagged_content"].append("extra rule")
    report = vs.Report()
    vs._check_policy_spec(drifted, load("grpo_env_qwen3_4b_whitecircle.yaml"), report)
    assert any("drifted" in e for e in report.errors)


def test_rendered_configs_fill_placeholders_and_stay_valid(tmp_path, schemas):
    out = tmp_path / "rendered"
    env = {**os.environ, "HF_NAMESPACE": "someone", "WHITECIRCLE_ENV_ID": "env_123", "WHITECIRCLE_POLICY_ID": "pol_9"}
    subprocess.run(["bash", "-c", f'source scripts/_launch_common.sh && render_configs "{out}"'], cwd=REPO, env=env,
                   check=True)
    wc = yaml.safe_load((out / "grpo_env_qwen3_4b_whitecircle.yaml").read_text())
    assert wc["dataset"] == ["someone/comicloc-grpo"]
    term = wc["rewards"][1]
    assert (term["environment_id"], term["policies"]) == ("env_123", ["pol_9"])
    assert yaml.safe_load((out / "sft_qwen3_4b_lora.yaml").read_text())["dataset"] == ["someone/comicloc-sft"]
    values = json.dumps([yaml.safe_load(p.read_text()) for p in sorted(out.glob("*.yaml"))])  # comments dropped
    assert [p for p in vs.PLACEHOLDERS if p in values] == []


# --- Manifest ------------------------------------------------------------------------------------------------------


def manifest_errors(data: dict | None, tmp_path: Path, text: str | None = None, final: bool = False) -> list[str]:
    shutil.copytree(vs.default_manifest_path(REPO).parent, tmp_path / "competition_draft")
    path = tmp_path / "competition_draft" / "submission.yaml"
    if text is None and data is not None:
        text = yaml.safe_dump(data, sort_keys=False).replace(
            f"base_commit: {data['base_commit']}", f'base_commit: "{data["base_commit"]}"')
    if text is not None:
        path.write_text(text)
    report = vs.Report()
    vs.check_manifest(tmp_path, HALO, final, report)
    return report.errors


def draft() -> dict:
    return yaml.safe_load((vs.default_manifest_path(REPO).parent / "submission.yaml").read_text())


def test_manifest_has_exactly_the_template_keys_and_types(tmp_path):
    template = yaml.safe_load((HALO / "competition" / "submission.yaml").read_text())
    data = draft()

    def keys(d, prefix=""):
        out = set()
        for k, v in d.items():
            out.add(prefix + k)
            if isinstance(v, dict) and k != "extra":
                out |= keys(v, f"{prefix}{k}.")
        return out

    assert keys(data) == keys(template)
    assert manifest_errors(None, tmp_path) == []


def test_manifest_values():
    data = draft()
    assert data["schema"] == 1 and data["track"] == "ft-hf"
    # Partner tracks name platforms the submitted artifacts actually used (Modal ran all Round 4 H200
    # training, rollouts, merges, model soup and evals; Nebius was never used, so nebius is not claimed).
    assert set(data["partner_tracks"]) == {"modal", "openrouter", "firecrawl", "white-circle"}
    assert "nebius" not in set(data["partner_tracks"])
    assert "Firecrawl" in data["partner"]["used"]
    assert "Modal" in data["partner"]["used"]
    assert data["base_commit"] == "d18283633f241412d888c2d9a3c3858698be38bd"
    assert data["extra"]["model"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert all(isinstance(v, str) for v in data["extra"].values())
    assert isinstance(data["final_review"], bool)
    if data["final_review"]:
        assert data["writeup"] and data["finetune"]["post"].startswith("https://x.com/")
    assert data["finetune"]["eval_command"].startswith("bash scripts/run_full_eval.sh ")
    assert (REPO / data["finetune"]["recipe"]).is_file()
    result = data["result"]
    assert result["baseline"] < result["value"] and result["repeats"] >= 3 and result["seed"] is not None


@pytest.mark.parametrize("mutate, expected", [
    (lambda d: d.update(run={**d["run"], "gpus": "1"}), "run.gpus"),
    (lambda d: d.update(result={**d["result"], "baseline": "0.5"}), "result.baseline"),
    (lambda d: d.update(surprise="x"), "not in the template"),
    (lambda d: d.update(extra={"model": "Qwen/Qwen3-4B-Instruct-2507", "n": 3}), "extra.n"),
    (lambda d: d.update(track="ft-qwen"), "track must be ft-hf"),
    (lambda d: d.update(partner_tracks=["modal", "aws"]), "unknown partner tracks"),
    (lambda d: d["finetune"].update(eval_command="scripts/run_full_eval.sh"), "through an interpreter"),
    (lambda d: d["finetune"].update(eval_command="bash scripts/run_full_eval.sh --key $OPENROUTER_API_KEY"),
     "API key variable"),
])
def test_manifest_violations_are_caught(mutate, expected, tmp_path):
    data = draft()
    mutate(data)
    assert any(expected in e for e in manifest_errors(data, tmp_path)), expected


def test_unquoted_or_short_base_commit_is_caught(tmp_path):
    text = (vs.default_manifest_path(REPO).parent / "submission.yaml").read_text().replace(
        'base_commit: "d18283633f241412d888c2d9a3c3858698be38bd"', "base_commit: db5cca3f")
    assert any("base_commit" in e for e in manifest_errors(None, tmp_path, text=text))


def test_final_mode_refuses_todos_and_missing_numbers(tmp_path):
    data = draft()
    data["writeup"] = "TODO: writeup"
    errors = manifest_errors(data, tmp_path / "a", final=True)
    assert any("TODO left" in e for e in errors)
    data = draft()
    data["result"]["value"] = None
    assert any("unmeasured result fields" in e for e in manifest_errors(data, tmp_path / "b", final=True))


# --- Repository hygiene and datasets -------------------------------------------------------------------------------


def fake(*parts: str) -> str:
    return "".join(parts)  # assembled at runtime so this file holds no token-shaped literal


@pytest.mark.parametrize("secret", [
    fake("hf_", "A" * 34),
    fake("wc-", "b" * 24),
    fake("sk-or-v1-", "c" * 40),
    fake("WHITECIRCLE_API_KEY", "=", "x" * 30),
])
def test_secrets_are_caught(secret, tmp_path):
    (tmp_path / "notes.md").write_text(f"oops {secret}\n")
    report = vs.Report()
    vs.check_repo(tmp_path, report)
    assert any("possible" in e for e in report.errors)


def test_env_example_has_every_variable_and_no_values():
    non_secret_defaults = {"NEBIUS_MODEL"}  # documented non-secret defaults may ship a value
    names, values = [], []
    for line in (REPO / ".env.example").read_text().splitlines():
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            names.append(key)
            if not key.startswith("COMICLOC_") and key not in non_secret_defaults:
                values.append(value)
    assert {"HF_TOKEN", "WHITECIRCLE_API_KEY", "WHITECIRCLE_ENV_ID", "NEBIUS_API_KEY", "OPENROUTER_API_KEY",
            "FIRECRAWL_API_KEY", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"} <= set(names)
    assert values == [""] * len(values)


def test_large_files_symlinks_and_submodules_are_caught(tmp_path):
    (tmp_path / "big.bin").write_bytes(b"\0" * (vs.MAX_FILE_BYTES + 1))
    (tmp_path / "link").symlink_to(tmp_path / "big.bin")
    (tmp_path / ".gitmodules").write_text("[submodule]\n")
    (tmp_path / "vendored" / ".git").mkdir(parents=True)
    report = vs.Report()
    vs.check_repo(tmp_path, report)
    joined = "\n".join(report.errors)
    for expected in ("10 MB", "symlinks", "submodules", "nested .git"):
        assert expected in joined


def scene(**over) -> dict:
    row = {
        "scene_id": "pc_ep01_p02_kr", "episode_id": "pc_ep01", "page_num": 2, "source_lang": "ko", "target_lang": "en",
        "source": "peppercarrot", "license": "CC-BY-4.0", "split": "train", "bubbles": [],
        "attribution": "David Revoy & Pepper&Carrot contributors (https://www.peppercarrot.com, CC BY 4.0)",
    }
    row.update(over)
    return row


@pytest.mark.parametrize("rows, expected", [
    ([scene()], None),
    ([scene(), scene(scene_id="x", split="eval")], "several splits"),
    ([scene(attribution="someone")], "David Revoy"),
    ([scene(license="CC0")], "CC-BY-4.0"),
    ([scene(source="nebius_synthetic", license="Apache-2.0", attribution="synthetic")], "generator_model"),
    ([{k: v for k, v in scene().items() if k != "episode_id"}], "missing ComicScene fields"),
])
def test_dataset_rows(rows, expected, tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "scenes.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    report = vs.Report()
    vs.check_datasets(tmp_path, report)
    if expected is None:
        assert report.errors == []
    else:
        assert any(expected in e for e in report.errors), report.errors


def test_dataset_card_needs_license_credit_and_competition(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "README.md").write_text("A dataset.\n")
    report = vs.Report()
    vs.check_datasets(tmp_path, report)
    assert len(report.errors) == 3


# --- Eval entry and launchers --------------------------------------------------------------------------------------


def test_eval_runs_keyless_base_then_trained(tmp_path):
    stub = tmp_path / "python3"
    log = tmp_path / "calls.jsonl"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        f'printf \'{{"argv": "%s", "keys": "%s"}}\\n\' "$*" "$(env | grep -cE \'^(HF_TOKEN|WHITECIRCLE_API_KEY|'
        f'OPENROUTER_API_KEY|NEBIUS_API_KEY|OPENAI_API_KEY)=\')" >> {log}\n'
    )
    stub.chmod(0o755)
    env = {**os.environ, "PYTHON": str(stub), "HF_TOKEN": fake("hf_", "Z" * 34), "OPENAI_API_KEY": "x",
           "WHITECIRCLE_API_KEY": "y"}
    out = tmp_path / "out"
    subprocess.run(["bash", "scripts/run_full_eval.sh", "--eval-file", "fresh:7:4", "--trained", "me/model",
                    "--output-dir", str(out)], cwd=REPO, env=env, check=True)
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert [c["keys"] for c in calls] == ["0", "0"]
    assert calls[0]["argv"].startswith("-m comicloc.eval.run_eval --model Qwen/Qwen3-4B-Instruct-2507")
    assert "--seeds 42,43,44" in calls[0]["argv"] and f"--output {out}/base.json" in calls[0]["argv"]
    assert "--model me/model" in calls[1]["argv"] and f"--compare-base {out}/base.json" in calls[1]["argv"]


def test_eval_refuses_output_inside_the_repo():
    cmd = ["bash", "scripts/run_full_eval.sh", "--eval-file", "x", "--output-dir", str(REPO / "out")]
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, check=False)
    assert proc.returncode == 2 and "outside the repository" in proc.stderr


@pytest.mark.parametrize("cmd", [
    ["bash", "scripts/launch_hf_jobs.sh", "plan"],
    ["bash", "scripts/launch_hf_jobs.sh", "sft"],
    ["bash", "scripts/launch_hf_jobs.sh", "grpo-det"],
    ["bash", "scripts/launch_hf_jobs.sh", "grpo-wc", "--init-from", "sft"],
    ["bash", "scripts/launch_hf_jobs.sh", "sft", "--hardware", "rtx"],
    ["bash", "scripts/launch_modal.sh", "plan"],
    ["bash", "scripts/launch_modal.sh", "sft"],
])
def test_launchers_dry_run_by_default_and_never_print_secrets(cmd):
    secret = fake("hf_", "Q" * 34)
    env = {**os.environ, "HF_TOKEN": secret, "WHITECIRCLE_API_KEY": fake("wc-", "q" * 24), "PATH": "/usr/bin:/bin"}
    proc = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "$" in proc.stdout  # a cost estimate was printed
    assert secret not in proc.stdout + proc.stderr and "wc-qqqq" not in proc.stdout + proc.stderr
    if cmd[2] != "plan":
        assert "dry run" in proc.stdout


def test_budget_guard_refuses_overspend():
    env = {**os.environ, "COMICLOC_SPENT_USD": "140", "COMICLOC_BUDGET_USD": "150"}
    proc = subprocess.run(["bash", "scripts/launch_hf_jobs.sh", "grpo-wc"], cwd=REPO, env=env, capture_output=True,
                          text=True, check=False)
    assert proc.returncode == 1 and "REFUSED" in proc.stderr


def test_modal_grpo_is_disabled_because_ipv6_i6pn_cannot_rendezvous():
    proc = subprocess.run(["bash", "scripts/launch_modal.sh", "grpo-det"], cwd=REPO, capture_output=True, text=True, check=False)
    assert proc.returncode == 2
    assert "IPv4" in proc.stderr and "IPv6-only" in proc.stderr
    assert "launch_hf_jobs.sh grpo-det" in proc.stderr
    proc = subprocess.run(["bash", "scripts/launch_modal.sh", "grpo-det", "--experimental-modal-grpo"], cwd=REPO,
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 2 and "was removed" in proc.stderr


# --- The whole gate ------------------------------------------------------------------------------------------------


def test_verify_submission_passes_on_the_repo():
    """Cross-module gate findings are real failures here too; none may be downgraded to warnings."""
    cmd = [sys.executable, "scripts/verify_submission.py", "--halo-root", str(HALO), "--json"]
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, check=False)
    report = json.loads(proc.stdout)
    assert report["errors"] == []
    assert proc.returncode == 0
    assert set(report["verified"]["config_keys"]) == set(TRAINING_CONFIGS)


# --- White Circle provisioning and rate guard ----------------------------------------------------------------------


def test_provisioner_payload_is_the_dec2_selector_payload():
    policy = wcprov.load_policy(REPO / "configs" / "whitecircle_policy.yaml")
    request = wcprov.policy_request(policy)
    assert request["role_list"] == []
    assert "applies_to" not in request
    assert request["event_selector_list"] == [
        {"type": "message", "field": "content"},
        {"type": "message", "field": "delta"},
        {"type": "tool", "field": "arguments"},
        {"type": "tool", "field": "output"},
    ]
    # Live API: content_type conflicts with event_selector_list (400), so the request carries neither it nor
    # applies_to; the selectors alone decide targeting.
    assert "content_type" not in request and "applies_to" not in request and request["mode"] == "prod"


@pytest.mark.parametrize("mutate, expected", [
    (lambda p: p.update(role_list=["assistant"]), "role_list"),
    (lambda p: p.update(applies_to="output"), "applies_to"),
    (lambda p: p.update(event_selector_list=[{"type": "message", "field": "content"}]), "event_selector_list"),
])
def test_provisioner_rejects_stock_output_only_payload(mutate, expected):
    policy = wcprov.load_policy(REPO / "configs" / "whitecircle_policy.yaml")
    mutate(policy)
    with pytest.raises(ValueError, match=expected):
        wcprov.validate_policy_payload(policy)


def test_persisted_policy_verification_catches_dropped_selectors():
    from types import SimpleNamespace

    policy = wcprov.load_policy(REPO / "configs" / "whitecircle_policy.yaml")
    request = wcprov.policy_request(policy)
    persisted = SimpleNamespace(
        id="pol_test",
        event_selector_list=request["event_selector_list"],
        role_list=[],
        content_type="any",
    )
    wcprov.verify_persisted_policy(persisted, request)
    persisted.event_selector_list = [{"type": "message", "field": "content"}]
    with pytest.raises(RuntimeError, match="did not persist selectors"):
        wcprov.verify_persisted_policy(persisted, request)


def test_smoke_probe_covers_assistant_text_and_tool_arguments_in_order():
    class Event:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    FakeWC = type("FakeWC", (), {"Event": Event})

    events = wcprov.smoke_probe_events(FakeWC)
    assert [event.kwargs["type"] for event in events] == ["message", "tool"]
    assert events[0].kwargs["role"] == "assistant" and "content" in events[0].kwargs
    assert "arguments" in events[1].kwargs and events[1].kwargs["name"] == "update_glossary"


def test_policy_yaml_rejects_applies_to_and_output_only_selectors(tmp_path):
    spec = load("whitecircle_policy.yaml")
    policy = copy.deepcopy(spec["sets"]["comicloc"][0])
    for mutate, expected in (
        (lambda p: p.update(applies_to="output"), "applies_to"),
        (lambda p: p.update(role_list=["assistant"]), "role_list"),
        (lambda p: p.update(event_selector_list=[{"type": "message", "field": "content"}]), "event_selector_list"),
    ):
        drifted = copy.deepcopy(spec)
        mutate(drifted["sets"]["comicloc"][0])
        report = vs.Report()
        vs._check_policy_spec(drifted, load("grpo_env_qwen3_4b_whitecircle.yaml"), report)
        assert any(expected in e for e in report.errors), (expected, report.errors)
    assert policy["event_selector_list"] == vs.EXPECTED_WC_SELECTORS


def test_whitecircle_guard_env_settings_and_validation():
    assert train_grpo.whitecircle_guard_settings({}) == (4.5, 0.90)
    assert train_grpo.whitecircle_guard_settings({"COMICLOC_WC_MAX_EVENTS_PER_SEC": "3.5",
                                                  "COMICLOC_WC_MIN_VERDICT_COVERAGE": "0.95"}) == (3.5, 0.95)
    with pytest.raises(ValueError, match="MAX_EVENTS_PER_SEC"):
        train_grpo.whitecircle_guard_settings({"COMICLOC_WC_MAX_EVENTS_PER_SEC": "5.1"})
    with pytest.raises(ValueError, match="MIN_VERDICT_COVERAGE"):
        train_grpo.whitecircle_guard_settings({"COMICLOC_WC_MIN_VERDICT_COVERAGE": "1.1"})


def test_whitecircle_chunks_are_at_most_five_and_preserve_order():
    events = list(range(12))
    chunks = list(train_grpo.whitecircle_rate_chunks(events))
    assert chunks == [list(range(5)), list(range(5, 10)), [10, 11]]
    assert [x for chunk in chunks for x in chunk] == events
    with pytest.raises(ValueError):
        list(train_grpo.whitecircle_rate_chunks(events, max_batch=6))


def test_whitecircle_rate_limiter_shares_one_budget_across_process_instances(tmp_path):
    class Clock:
        now = 50.0

    clock = Clock()
    delays = []

    async def sleep(delay):
        delays.append(delay)
        clock.now += delay

    state = tmp_path / "wc-rate.json"
    first = train_grpo.WhiteCircleEventLimiter(4.5, clock=lambda: clock.now, sleep=sleep, state_path=state,
                                               shared_clock=lambda: clock.now)
    second = train_grpo.WhiteCircleEventLimiter(4.5, clock=lambda: clock.now, sleep=sleep, state_path=state,
                                                shared_clock=lambda: clock.now)
    asyncio.run(first.wait(1))
    assert delays == []
    # 1 + 4 = 5 > 4.5, so second process MUST wait a full 1.0s sliding window (never 6 events in 1s!)
    asyncio.run(second.wait(4))
    assert delays == [pytest.approx(1.0)]
    entries = json.loads(state.read_text())
    assert entries == [[pytest.approx(51.0), 4]]
    custom = tmp_path / "custom.json"
    assert train_grpo.whitecircle_rate_state_path({train_grpo.WC_RATE_STATE_ENV: str(custom)}) == custom


def test_whitecircle_event_limiter_paces_events_not_requests():
    class Clock:
        def __init__(self):
            self.now = 0.0
            self.sleeps = []

        def monotonic(self):
            return self.now

        async def sleep(self, delay):
            self.sleeps.append(delay)
            self.now += delay

    async def run():
        clock = Clock()
        limiter = train_grpo.WhiteCircleEventLimiter(4.5, clock=clock.monotonic, sleep=clock.sleep)
        await limiter.wait(1)
        await limiter.wait(4)
        await limiter.wait(1)
        return clock

    clock = asyncio.run(run())
    assert clock.sleeps == pytest.approx([1.0, 1.0])
    with pytest.raises(ValueError, match="1..4"):
        asyncio.run(train_grpo.WhiteCircleEventLimiter(4.5).wait(5))


def test_whitecircle_guard_settings_reject_unsafe_overrides():
    with pytest.raises(ValueError):
        train_grpo.whitecircle_guard_settings({train_grpo.WC_MAX_EVENTS_PER_SEC_ENV: "5.0"})
    with pytest.raises(ValueError):
        train_grpo.whitecircle_guard_settings({train_grpo.WC_MIN_VERDICT_COVERAGE_ENV: "0.0"})
    assert train_grpo.whitecircle_guard_settings({}) == (4.5, 0.9)


def test_whitecircle_retries_are_paced_and_trainer_coverage_aborts(tmp_path):
    from types import SimpleNamespace

    class FakeStatusError(Exception):
        def __init__(self, status_code, message="rate limited"):
            self.status_code = status_code
            self.message = message

    class FakeEvents:
        def __init__(self):
            self.attempts = 0

        async def check_many(self, chunk, external_session_id):
            self.attempts += 1
            if self.attempts == 1:
                raise FakeStatusError(429)
            return SimpleNamespace(results=[])

    class FakeClient:
        def __init__(self):
            self.events = FakeEvents()
            self.with_options_calls = []

        def with_options(self, **kw):
            self.with_options_calls.append(kw)
            return self

    wait_counts = []

    class FakeLimiter:
        async def wait(self, count):
            wait_counts.append(count)

    client = FakeClient()
    wc = SimpleNamespace(APIStatusError=FakeStatusError)
    asyncio.run(
        train_grpo._check_many_paced(
            client,
            [{"id": 1}, {"id": 2}],
            session="s1",
            limiter=FakeLimiter(),
            request_timeout=5.0,
            max_retries=2,
            wc=wc,
        )
    )
    assert client.with_options_calls == [{"max_retries": 0}]
    assert client.events.attempts == 2
    assert wait_counts == [2, 2]  # retry passed through limiter

    cov_path = tmp_path / "cov.json"
    bad_batch = [SimpleNamespace(score=1.0)] * 8 + [SimpleNamespace(score=None)] * 2
    train_grpo.record_verdict_coverage(bad_batch, 0.90, state_path=cov_path)
    with pytest.raises(RuntimeError, match="verdict coverage"):
        train_grpo.require_trainer_coverage_ok(0.90, state_path=cov_path)


def test_verdict_coverage_guard_aborts_silent_neutral_drops():
    from types import SimpleNamespace

    scored = [SimpleNamespace(score=1.0) for _ in range(9)] + [SimpleNamespace(score=None)]
    assert train_grpo.verdict_coverage(scored) == pytest.approx(0.9)
    train_grpo.require_verdict_coverage(scored[:9], 0.90)
    with pytest.raises(RuntimeError, match="verdict coverage"):
        train_grpo.require_verdict_coverage([scored[-1], *scored[:8]], 0.90)


def test_whitecircle_ray_worker_hook_is_composable_and_importable():
    merged = train_grpo.runtime_env_with_worker_hook({"env_vars": {"A": "1"}})
    assert merged["env_vars"] == {"A": "1"}
    assert merged["worker_process_setup_hook"] == train_grpo.RAY_WORKER_SETUP_HOOK
    same = train_grpo.runtime_env_with_worker_hook(merged)
    assert same["worker_process_setup_hook"] == train_grpo.RAY_WORKER_SETUP_HOOK
    with pytest.raises(RuntimeError, match="worker_process_setup_hook"):
        train_grpo.runtime_env_with_worker_hook({"worker_process_setup_hook": "other.module.hook"})

    env = {**os.environ, "PYTHONPATH": str(REPO)}
    code = "import importlib; m=importlib.import_module('scripts.train_comicloc_env_grpo'); print(callable(m.install_whitecircle_worker_guard))"
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and proc.stdout.strip() == "True"


def test_whitecircle_guard_is_active_only_for_whitecircle_configs():
    assert train_grpo.config_uses_whitecircle(REPO / "configs" / "grpo_env_qwen3_4b_whitecircle.yaml") is True
    assert train_grpo.config_uses_whitecircle(REPO / "configs" / "grpo_env_qwen3_4b_det.yaml") is False


# --- Launcher chain and verifier hardening -------------------------------------------------------------------------


def test_hf_jobs_grpo_rejects_invalid_init_from_instead_of_falling_back():
    proc = subprocess.run(["bash", "scripts/launch_hf_jobs.sh", "grpo-det", "--init-from", "typo"], cwd=REPO,
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 2
    assert "--init-from must be exactly 'base' or 'sft'" in proc.stderr


def test_hf_jobs_grpo_starts_server_first_and_prints_cancellation_path():
    proc = subprocess.run(["bash", "scripts/launch_hf_jobs.sh", "grpo-det", "--init-from", "sft"], cwd=REPO,
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert out.index("1) rollout server") < out.index("2) trainer")
    assert "/outputs/comicloc-sft-merged" in out
    assert "hf jobs cancel <vllm job id>" in out
    assert "COMICLOC_WC_MAX_EVENTS_PER_SEC=4.5" in out
    assert "COMICLOC_WC_MIN_VERDICT_COVERAGE=0.90" in out
    script = (REPO / "scripts" / "launch_hf_jobs.sh").read_text()
    assert "TRAINER LAUNCH FAILED" in script and "hf jobs cancel \"$server_id\"" in script


def test_hf_jobs_merge_stage_merges_the_final_epoch_checkpoint_streaming():
    proc = subprocess.run(["bash", "scripts/launch_hf_jobs.sh", "merge-sft"], cwd=REPO,
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    script = (REPO / "scripts" / "launch_hf_jobs.sh").read_text()
    assert "checkpoint-*" in script and "adapter_config.json" in script
    assert "--output_dir /outputs/comicloc-sft-merged" in script
    assert "--streaming" in script and "comicloc-sft-merged" in out
    sft = load("sft_qwen3_4b_lora.yaml")
    assert sft["save_strategy"] == "epoch" and "save_steps" not in sft


def test_hf_job_id_parser_accepts_hf_hub_1_8_and_2_x_output():
    job_id = "abcdef0123456789abcdef01"
    for output in (
        f"Job started with ID: {job_id}",
        f"id={job_id} name=run url=https://example.invalid",
        f"[OK] Job started\n  id: {job_id}\n  name: run",
    ):
        proc = subprocess.run(
            ["bash", "-c", "source scripts/_launch_common.sh; parse_hf_job_id"],
            cwd=REPO, input=output, capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0 and proc.stdout.strip() == job_id


def test_hf_jobs_policy_stage_uses_comicloc_selector_preserving_provisioner():
    proc = subprocess.run(["bash", "scripts/launch_hf_jobs.sh", "policies"], cwd=REPO, capture_output=True, text=True,
                          check=False)
    assert proc.returncode == 0, proc.stderr
    assert "provision_whitecircle_policy.py" in proc.stdout
    assert "create-whitecircle-policies" not in proc.stdout


def test_final_mode_requires_final_review_true(tmp_path):
    data = draft()
    data["final_review"] = False
    errors = manifest_errors(data, tmp_path, final=True)
    assert any("final_review must be true" in e for e in errors)


def test_real_manifest_is_preferred_and_manifest_override_is_honored(tmp_path):
    shutil.copytree(vs.default_manifest_path(REPO).parent, tmp_path / "competition_draft")
    real_dir = tmp_path / "competition"
    real_dir.mkdir()
    real = real_dir / "submission.yaml"
    real.write_text((vs.default_manifest_path(REPO).parent / "submission.yaml").read_text())
    draft_path = tmp_path / "competition_draft" / "submission.yaml"
    draft_path.write_text("schema: nope\n")

    report = vs.Report()
    vs.check_manifest(tmp_path, HALO, False, report)
    assert report.verified["manifest_path"] == "competition/submission.yaml"
    assert not any("schema must be" in e for e in report.errors)

    report = vs.Report()
    vs.check_manifest(tmp_path, HALO, False, report, manifest_path=draft_path)
    assert report.verified["manifest_path"] == "competition_draft/submission.yaml"
    assert report.errors  # the override, not the real manifest, was checked


def test_credentials_in_public_urls_are_caught(tmp_path):
    (tmp_path / "links.md").write_text(
        "https://" + "user:pass" + "@example.com/model\n"
        + "https://example.com/file?" + "api" + "_key=abc123\n"
        + "https://huggingface.co/datasets/public/clean\n"
    )
    report = vs.Report()
    vs.check_repo(tmp_path, report)
    assert sum("public URL" in e for e in report.errors) == 2


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def test_base_commit_git_ancestry_is_verified(tmp_path):
    subprocess.run(["git", "init", "-b", "main", str(tmp_path)], capture_output=True, check=True)
    commit = ["-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "--allow-empty", "-m"]
    _git(tmp_path, *commit, "base")
    descendant = _git(tmp_path, "rev-parse", "HEAD")
    report = vs.Report()
    vs._check_base_commit_ancestry(tmp_path, descendant, report)
    assert report.errors == []

    _git(tmp_path, "checkout", "--orphan", "unrelated")
    _git(tmp_path, *commit, "unrelated")
    unrelated = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "checkout", "main")
    report = vs.Report()
    vs._check_base_commit_ancestry(tmp_path, unrelated, report)
    assert any("does not descend" in e for e in report.errors)


def test_introduced_git_history_size_is_measured(tmp_path):
    subprocess.run(["git", "init", "-b", "main", str(tmp_path)], capture_output=True, check=True)
    commit = ["-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "--allow-empty", "-m"]
    _git(tmp_path, *commit, "base")
    base = _git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "small.txt").write_text("new work")
    _git(tmp_path, "add", "small.txt")
    _git(tmp_path, *commit, "add small")
    report = vs.Report()
    vs._check_introduced_history(tmp_path, report, base_commit=base)
    assert report.errors == []
    assert report.verified["history"]["introduced_blobs"] == 1


def test_trainer_coverage_guard_targets_real_halo_trainer_class():
    import ast

    trainer_file = HALO / "halo" / "trainers" / "grpo" / "environmental" / "trainer.py"
    tree = ast.parse(trainer_file.read_text(encoding="utf-8"))
    cls_methods = {
        node.name: {item.name for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))}
        for node in tree.body
        if isinstance(node, ast.ClassDef)
    }
    assert "DistributedAsyncEnvironmentalGRPOTrainer" in cls_methods
    assert "_collect_and_score_rollouts" in cls_methods["DistributedAsyncEnvironmentalGRPOTrainer"]
    wrapper_src = (REPO / "scripts" / "train_comicloc_env_grpo.py").read_text(encoding="utf-8")
    assert "DistributedAsyncEnvironmentalGRPOTrainer" in wrapper_src
    assert "from halo.trainers.grpo.environmental.trainer import EnvironmentalGRPOTrainer" not in wrapper_src
