"""Round 4: the three *_r4.yaml configs against the Halo 1.3.0 checkout, and the Modal app and launcher offline.

    uv run --extra dev --offline pytest -q tests/test_modal_r4.py

Nothing here imports Modal, Halo, torch or a network: scripts/modal_app.py is loaded with a recording stub of the
`modal` module, and the launcher only runs in dry-run mode with no `modal` on PATH.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import py_compile
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import verify_submission as vs

HALO = Path(os.environ.get("HALO_CHECKOUT", vs.DEFAULT_HALO_ROOT)).resolve()
SFT, DET, WC = "sft_qwen3_4b_lora_r4.yaml", "grpo_env_qwen3_4b_det_r4.yaml", "grpo_env_qwen3_4b_whitecircle_r4.yaml"
R4_CONFIGS = {SFT: "sft", DET: "grpo/environmental", WC: "grpo/environmental"}
APP = REPO / "scripts" / "modal_app.py"
LAUNCHER = REPO / "scripts" / "launch_modal.sh"
needs_halo = pytest.mark.skipif(not (HALO / "halo").is_dir(), reason=f"Halo checkout not found at {HALO}")


def load(name: str) -> dict:
    return yaml.safe_load((REPO / "configs" / name).read_text())


# --- Configs against Halo 1.3.0 ------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def schemas() -> dict[str, vs.EntrypointSchema]:
    index = vs.index_halo_classes(HALO)
    return {ep: vs.load_entrypoint_schema(HALO, ep, index) for ep in vs.ENTRYPOINTS}


@needs_halo
@pytest.mark.parametrize("name", sorted(R4_CONFIGS))
def test_every_r4_key_is_declared_by_a_halo_dataclass(name, schemas):
    schema = schemas[R4_CONFIGS[name]]
    assert [key for key in load(name) if schema.source_of(key) is None] == []
    report = vs.Report()
    vs._check_config_values(name, load(name), report)
    assert report.errors == []


@needs_halo
def test_r4_reward_terms_use_only_halo_term_fields():
    terms = vs.reward_term_fields(HALO)
    for name in (DET, WC):
        for term in load(name)["rewards"]:
            assert term["source"] in terms
            assert set(term) <= terms[term["source"]], (name, set(term) - terms[term["source"]])


@needs_halo
def test_an_undeclared_r4_key_would_be_caught(schemas):
    config = load(SFT) | {"learning_rate_typo": 1.0e-5}
    assert [k for k in config if schemas["sft"].source_of(k) is None] == ["learning_rate_typo"]


def test_sft_r4_values():
    sft = load(SFT)
    expected = {
        "model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507", "dataset": ["HF_NAMESPACE/comicloc-sft-v4"],
        "use_peft": True, "lora_r": 64, "lora_alpha": 128, "num_train_epochs": 2.0, "learning_rate": 5.0e-05,
        "warmup_steps": 15, "max_length": 6144, "packing": True, "eval_strategy": "steps", "eval_steps": 40,
        "save_strategy": "epoch", "report_to": "none", "tools_field": "tools",
    }
    assert {k: sft.get(k) for k in expected} == expected
    assert sft["save_total_limit"] >= 2  # keeps the epoch-1 and epoch-2 adapters
    assert "test_size" not in sft


def test_grpo_r4_values():
    expected = {
        "model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507", "dataset": ["HF_NAMESPACE/comicloc-grpo-v4"],
        "environment_type": "comicloc", "use_peft": True, "lora_r": 32, "lora_alpha": 64, "max_steps": 60,
        "eval_steps": 20, "save_steps": 20, "learning_rate": 8.0e-06, "beta": 0.02, "num_generations": 8,
        "num_generations_eval": 1, "per_device_train_batch_size": 1, "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 32, "use_chunked_grpo_logprobs": True, "rollout_max_tokens": 3072,
        "max_prompt_length": 4096, "report_to": "none",
    }
    for name in (DET, WC):
        cfg = load(name)
        assert {k: cfg.get(k) for k in expected} == expected, name
        assert "test_size" not in cfg


def test_det_and_wc_r4_differ_only_in_rewards_and_output_dir():
    det, wc = load(DET), load(WC)
    assert {k for k in set(det) | set(wc) if det.get(k) != wc.get(k)} == {"rewards", "output_dir"}
    assert det["rewards"] == [{"source": "environment"}]
    assert wc["rewards"][0] == {"source": "environment"}
    (term,) = [t for t in wc["rewards"] if t["source"] == "whitecircle"]
    assert term == {
        "source": "whitecircle", "name": "comicloc_policy", "environment_id": "WHITECIRCLE_ENV_ID",
        "policies": ["WHITECIRCLE_POLICY_ID"], "region": "us", "view": "full", "weight": 0.18,
        "max_concurrency": 1, "on_error": "neutral",
    }
    assert det["output_dir"] != wc["output_dir"]
    # The repo's own ablation gate, run on the R4 pair.
    report = vs.Report()
    original = vs.ABLATION_PAIRS
    try:
        vs.ABLATION_PAIRS = ((DET, WC),)
        vs._check_ablation({DET: det, WC: wc}, report)
        assert report.errors == []
        vs._check_ablation({DET: det, WC: wc | {"learning_rate": 1.0e-5}}, report)
        assert any("differ outside" in e for e in report.errors)
    finally:
        vs.ABLATION_PAIRS = original


def test_wc_r4_term_matches_the_live_r2_policy_spec():
    report = vs.Report()
    vs._check_policy_spec(load("whitecircle_policy_r2.yaml"), load(WC), report, spec_name="whitecircle_policy_r2.yaml",
                          func_name="policies_file_r2", weight_override=0.18)
    assert report.errors == []


@needs_halo
def test_rendered_r4_configs_fill_placeholders_and_stay_valid(tmp_path, schemas):
    out = tmp_path / "rendered"
    env = {**os.environ, "HF_NAMESPACE": "someone", "WHITECIRCLE_ENV_ID": "env_123", "WHITECIRCLE_POLICY_ID": "pol_9"}
    subprocess.run(["bash", "-c", f'source scripts/_launch_common.sh && render_configs "{out}"'], cwd=REPO, env=env,
                   check=True)
    sft = yaml.safe_load((out / SFT).read_text())
    wc = yaml.safe_load((out / WC).read_text())
    assert sft["dataset"] == ["someone/comicloc-sft-v4"]
    assert wc["dataset"] == ["someone/comicloc-grpo-v4"]
    assert (wc["rewards"][1]["environment_id"], wc["rewards"][1]["policies"]) == ("env_123", ["pol_9"])
    for name, ep in R4_CONFIGS.items():
        rendered = yaml.safe_load((out / name).read_text())
        assert [p for p in vs.PLACEHOLDERS if p in json.dumps(rendered)] == []
        assert [k for k in rendered if schemas[ep].source_of(k) is None] == []


# --- scripts/modal_app.py ------------------------------------------------------------------------------------------


class _Recorder:
    """Stands in for every modal object: records chained calls, and decorators return the function unchanged."""

    def __init__(self, log: list, name: str):
        self._log, self._name = log, name

    def __getattr__(self, attr):
        def call(*args, **kwargs):
            self._log.append((f"{self._name}.{attr}", args, kwargs))
            return _Recorder(self._log, f"{self._name}.{attr}")
        return call

    def function(self, *args, **kwargs):
        self._log.append((f"{self._name}.function", args, kwargs))
        return lambda fn: fn

    def local_entrypoint(self, *args, **kwargs):
        return lambda fn: fn


def load_app(monkeypatch, gpu: str | None = None, base: str | None = None):
    log: list = []
    stub = types.ModuleType("modal")
    stub.App = lambda *a, **k: _Recorder(log, "App")
    for cls in ("Image", "Volume", "Secret"):
        setattr(stub, cls, _Recorder(log, cls))
    monkeypatch.setitem(sys.modules, "modal", stub)
    for var, value in (("COMICLOC_MODAL_GPU", gpu), ("COMICLOC_BASE_MODEL", base)):
        if value is None:
            monkeypatch.delenv(var, raising=False)
        else:
            monkeypatch.setenv(var, value)
    spec = importlib.util.spec_from_file_location("comicloc_modal_app_under_test", APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, log


def calls(log, name):
    return [(a, k) for n, a, k in log if n == name]


def test_modal_app_compiles_and_parses():
    py_compile.compile(str(APP), doraise=True)
    tree = ast.parse(APP.read_text())
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert {"train_sft", "merge_adapter", "run_benchmarks", "upload_private", "main"} <= names


def test_modal_app_follows_the_halo_modal_recipe(monkeypatch):
    app, log = load_app(monkeypatch)
    registries = [a[0] for a, _ in calls(log, "Image.from_registry")]
    assert registries == ["public.ecr.aws/whitecircle/halo:hopper-1.3.0",
                          "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"]
    ((vol_args, vol_kwargs),) = calls(log, "Volume.from_name")
    assert vol_args == ("comicloc-runs",) and vol_kwargs == {"create_if_missing": True, "version": 2}
    assert [a for a, _ in calls(log, "Secret.from_name")] == [("huggingface-secret",)]
    envs = [a[0] for n, a, _ in log if n.endswith(".env")]
    assert len(envs) == 2
    for env in envs:
        assert {k: env[k] for k in ("HF_HOME", "HF_DATASETS_CACHE", "HALO_IN_CONTAINER", "OPENBLAS_NUM_THREADS",
                                    "OMP_NUM_THREADS", "MKL_NUM_THREADS")} == {
            "HF_HOME": "/outputs/hf", "HF_DATASETS_CACHE": "/tmp/hf_datasets", "HALO_IN_CONTAINER": "1",
            "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    assert envs[1]["PYTHONPATH"].endswith("/opt/vllm_patches:/opt/nccl_compat")  # the vLLM image's own patches
    assert sum(1 for n, a, _ in log if n.endswith(".entrypoint") and a == ([],)) == 2
    functions = [k for _, k in calls(log, "App.function")]
    assert all(k["volumes"] and list(k["volumes"]) == ["/outputs"] for k in functions)
    gpus = [k.get("gpu") for k in functions]
    assert gpus == ["H200", None, "H200", None]  # sft, merge (CPU), eval, upload (CPU)
    eval_fn = functions[2]
    assert "secrets" not in eval_fn  # the eval is keyless
    assert app.timeout_seconds("eval") == 3600 and app.timeout_seconds("sft-r4") == 5400


def test_b200_and_8b_select_blackwell_and_double_the_gpu_timeouts(monkeypatch):
    app, log = load_app(monkeypatch, gpu="B200", base="Qwen/Qwen3-8B")
    assert calls(log, "Image.from_registry")[0][0] == ("public.ecr.aws/whitecircle/halo:blackwell-1.3.0",)
    assert [k.get("gpu") for _, k in calls(log, "App.function")] == ["B200", None, "B200", None]
    assert app.timeout_seconds("sft-r4") == 2 * 5400 and app.timeout_seconds("merge") == 1800


@pytest.mark.parametrize("gpu,base", [("T4", None), (None, "Qwen/Qwen3-32B")])
def test_unsupported_gpu_or_base_model_is_refused_at_import(monkeypatch, gpu, base):
    with pytest.raises(RuntimeError):
        load_app(monkeypatch, gpu=gpu, base=base)


def test_secrets_are_named_never_inlined_and_upload_is_private():
    text = APP.read_text()
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "from_dict":
            pytest.fail("secrets must come from the named Modal secret, not from_dict literals")
        if isinstance(node, ast.keyword) and node.arg == "private":
            assert isinstance(node.value, ast.Constant) and node.value.value is True
    create = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "create_repo"]
    assert len(create) == 1 and any(k.arg == "private" and k.value.value is True for k in create[0].keywords)
    assert "model_info(repo_id).private" in text  # an existing public repo is refused, not silently reused
    assert [name for name, pattern in vs.SECRET_PATTERNS.items() if pattern.search(text)] == []


def test_volume_paths_are_confined_to_outputs(monkeypatch):
    app, _ = load_app(monkeypatch)
    assert app.volume_path("comicloc-r4-sft-merged") == Path("/outputs/comicloc-r4-sft-merged")
    assert app.volume_path("/outputs/comicloc-r4-sft/checkpoint-10") == Path("/outputs/comicloc-r4-sft/checkpoint-10")
    for bad in ("", "/etc/passwd", "../x", "a/../../b", "a b", "/outputs/"):
        with pytest.raises(ValueError):
            app.volume_path(bad)


def test_adapter_resolution_and_epoch_checkpoints(monkeypatch, tmp_path):
    app, _ = load_app(monkeypatch)
    run = tmp_path / "comicloc-r4-sft"
    for step in (58, 116):
        (run / f"checkpoint-{step}").mkdir(parents=True)
        (run / f"checkpoint-{step}" / "adapter_config.json").write_text("{}")
    (run / "checkpoint-9").mkdir()  # no adapter: ignored
    assert app.resolve_adapter_dir(run) == run / "checkpoint-116"  # numeric, not lexical, order
    assert app.resolve_adapter_dir(run / "checkpoint-58") == run / "checkpoint-58"
    assert app.epoch_checkpoints(run) == [str(run / "checkpoint-58"), str(run / "checkpoint-116")]
    with pytest.raises(FileNotFoundError):
        app.resolve_adapter_dir(tmp_path / "missing")


def test_a_merged_dir_without_the_marker_is_refused(monkeypatch, tmp_path):
    app, _ = load_app(monkeypatch)
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(RuntimeError, match="interrupted merge"):
        app.check_model_dir(tmp_path)
    (tmp_path / app.MERGE_MARKER).write_text("{}")
    app.check_model_dir(tmp_path)


def test_eval_runs_three_keyless_benchmarks_with_compare_base(monkeypatch, tmp_path):
    app, _ = load_app(monkeypatch)
    base = tmp_path / "base"
    base.mkdir()
    (base / "eval.json").write_text("{}")
    cmds = dict(app.benchmark_commands("/outputs/m", "someone", "42,43,44", tmp_path / "m", base))
    assert list(cmds) == ["eval", "fresh_eval", "general_cap"]
    assert "hf://datasets/someone/comicloc-scenes/eval.jsonl" in cmds["eval"]
    assert "hf://datasets/someone/comicloc-scenes/fresh_eval.jsonl" in cmds["fresh_eval"]
    assert cmds["general_cap"][:3] == ["python3", "-m", "comicloc.eval.general_cap"]
    assert all(c[c.index("--seeds") + 1] == "42,43,44" for c in cmds.values())
    assert "--compare-base" in cmds["eval"] and "--compare-base" not in cmds["fresh_eval"]
    with pytest.raises(ValueError):
        app.benchmark_commands("m", "<HF_NAMESPACE>", "42", tmp_path, None)
    env = app.keyless_env({"HF_TOKEN": "x", "WHITECIRCLE_API_KEY": "y", "PATH": "/bin"})
    assert "HF_TOKEN" not in env and "WHITECIRCLE_API_KEY" not in env and env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert app.benchmark_ok("general_cap", 2) and not app.benchmark_ok("eval", 2)
    assert app.eval_tag("Qwen/Qwen3-4B-Instruct-2507") == "base"
    assert app.eval_tag("/outputs/comicloc-r4-sft-merged") == "comicloc-r4-sft-merged"


def test_model_card_reports_the_three_benchmarks(monkeypatch):
    app, _ = load_app(monkeypatch)
    card = app.model_card("me/comicloc-r4", "Qwen/Qwen3-4B-Instruct-2507", "/outputs/x", {
        "eval": {"primary_metric": "composite", "primary_mean": 0.61234, "primary_std": 0.01},
        "general_cap": {"aggregate": {"general_accuracy": {"mean": 0.9, "std": 0.0}}},
    })
    assert card.startswith("---\nlicense: apache-2.0\nbase_model: Qwen/Qwen3-4B-Instruct-2507")
    assert "| eval | composite | 0.6123 | 0.0100 |" in card
    assert "| general_cap | general_accuracy | 0.9000 | 0.0000 |" in card


# --- scripts/launch_modal.sh ---------------------------------------------------------------------------------------


def launch(*args: str, **env: str) -> subprocess.CompletedProcess:
    full = {**os.environ, "PATH": "/usr/bin:/bin", "HF_NAMESPACE": "someone", **env}
    return subprocess.run(["bash", str(LAUNCHER), *args], cwd=REPO, env=full, capture_output=True, text=True,
                          check=False)


def test_launcher_syntax():
    subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)


@pytest.mark.parametrize("args,expected", [
    (["sft-r4"], "--stage sft-r4 --gpu H200 --base-model Qwen/Qwen3-4B-Instruct-2507"),
    (["sft-r4", "--gpu", "B200", "--base-model", "Qwen/Qwen3-8B"], "--stage sft-r4 --gpu B200 --base-model Qwen/Qwen3-8B"),
    (["merge", "--adapter", "comicloc-r4-sft", "--dst", "comicloc-r4-sft-merged"],
     "--adapter comicloc-r4-sft --dst comicloc-r4-sft-merged"),
    (["eval", "--model", "/outputs/comicloc-r4-sft-merged"], "--model /outputs/comicloc-r4-sft-merged --namespace someone"),
    (["upload-private", "--model", "/outputs/m", "--repo-id", "someone/m"], "--model /outputs/m --repo-id someone/m"),
    (["sync-eval", "--sync-dir", "/tmp/r4"], "modal volume get --force comicloc-runs /eval_r4 /tmp/r4"),
])
def test_launcher_dry_runs_print_the_exact_command(args, expected):
    secret = "hf_" + "Q" * 34
    proc = launch(*args, HF_TOKEN=secret)
    assert proc.returncode == 0, proc.stderr
    assert "dry run" in proc.stdout and expected in proc.stdout.replace("\\,", ",")
    assert secret not in proc.stdout + proc.stderr


def test_plan_prices_the_h200_chain_under_the_200_usd_budget():
    proc = launch("plan")
    assert proc.returncode == 0, proc.stderr
    assert "sft-r4    modal          1x H200     @ $4.54/GPU-h" in proc.stdout
    assert "cap 1.50 GPU-h <= $6.81" in proc.stdout and "cap 1.00 GPU-h <= $4.54" in proc.stdout
    assert "R4 Modal chain worst case: $25.97" in proc.stdout
    assert "of $200" in proc.stdout


def test_launcher_caps_equal_the_modal_function_timeouts(monkeypatch):
    app, _ = load_app(monkeypatch)
    out = launch("plan").stdout
    caps = dict(re.findall(r"^  (\S+)\s+modal .*cap\s+([\d.]+)(?:h| GPU-h)", out, re.MULTILINE))
    assert {k: float(v) for k, v in caps.items()} == {
        "sft-r4": app.CAP_HOURS["sft-r4"], "merge": app.CAP_HOURS["merge"], "eval-r4": app.CAP_HOURS["eval"],
        "upload-private": app.CAP_HOURS["upload-private"]}


def test_budget_guard_refuses_a_stage_and_a_plan_over_the_modal_budget():
    proc = launch("sft-r4", COMICLOC_MODAL_SPENT_USD="195")
    assert proc.returncode == 1 and "REFUSED" in proc.stderr and "COMICLOC_MODAL_BUDGET_USD" in proc.stderr
    proc = launch("plan", COMICLOC_MODAL_BUDGET_USD="20")
    assert proc.returncode == 1 and "REFUSED" in proc.stderr


@pytest.mark.parametrize("args", [["sft-r4", "--gpu", "T4"], ["sft-r4", "--base-model", "Qwen/Qwen3-32B"],
                                  ["merge"], ["upload-private", "--model", "/outputs/m"], ["nope"]])
def test_launcher_rejects_bad_input(args):
    assert launch(*args).returncode == 2


@pytest.mark.parametrize("stage,config", [("grpo-det-r4", DET), ("grpo-wc-r4", WC)])
def test_r4_grpo_is_refused_on_modal_with_the_hf_jobs_path(stage, config):
    proc = launch(stage)
    assert proc.returncode == 2
    assert "IPv4" in proc.stderr and "IPv6-only" in proc.stderr
    assert f"launch_hf_jobs.sh {stage.removesuffix('-r4')}" in proc.stderr
    assert config in proc.stderr and "COMICLOC_REWARD_PROFILE=r4" in proc.stderr
    assert "COMICLOC_WC_MAX_EVENTS_PER_SEC=4.5" in proc.stderr and "COMICLOC_WC_MIN_VERDICT_COVERAGE=0.90" in proc.stderr
