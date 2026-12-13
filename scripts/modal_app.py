"""ComicLoc-Agent round 4 on Modal with the Halo 1.3.0 images. Launch through scripts/launch_modal.sh, which renders
the configs, prints the cost estimate and enforces the budget before calling `modal run`.

Architecture (Halo human-docs/modal.md, "SFT on one B200 with whitehalo", on one H200 by default):
  - one Modal App, one Volume v2 `comicloc-runs` mounted at /outputs (HF_HOME=/outputs/hf, datasets cache on local
    disk), `.entrypoint([])` on every Halo image, whitehalo inside the training image (HALO_IN_CONTAINER=1);
  - the GPU family picks the image: H200 -> halo:hopper-1.3.0, B200 -> halo:blackwell-1.3.0. Modal resolves `gpu=`
    and `image=` when this module is imported, so the launcher passes the GPU and base model as
    COMICLOC_MODAL_GPU / COMICLOC_BASE_MODEL and the entrypoint refuses a mismatched --gpu / --base-model;
  - eval runs on halo:vllm-0.32.0-1.3.0 (one image serves Hopper and Blackwell) with no secret attached: keyless.

Stages (entrypoint --stage):
  sft-r4          Halo SFT of configs/sft_qwen3_4b_lora_r4.yaml -> /outputs/comicloc-r4-sft/checkpoint-* (epoch 1, 2)
  sft             the round 1 config, kept for the existing dry-run path
  merge           `halo run merge-peft-adapters --streaming` into /tmp, then copied to /outputs/<dst> with a
                  completion marker written last; consumers refuse a merged directory without the marker
  eval            eval.jsonl (135 scenes), fresh_eval.jsonl (25 scenes) and general_cap (24 items), seeds 42,43,44,
                  -> /outputs/eval_r4/<tag>/{eval,fresh_eval,general_cap}.json, Base-vs-Trained when base exists
  upload-private  a completed merged checkpoint + model card to a PRIVATE Hub model repo
Environmental GRPO is not a Modal stage: modal.md has no Modal recipe for it. The rollout server and the trainer ship
in different images (halo:vllm-* vs halo:hopper-*), so they need two containers, and Halo 1.3.0 weight-sync rendezvous
is IPv4-only (socket.gethostbyname) while Modal's cross-container i6pn network is IPv6-only.

Secrets: the named Modal secret `huggingface-secret` (HF_TOKEN), attached to sft, merge and upload only.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import modal

HALO_VERSION = "1.3.0"
VLLM_TAG = f"vllm-0.32.0-{HALO_VERSION}"
DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
# Supported --base-model values -> wall-clock scale of the GPU stage timeouts (8B ~ 2x the 4B step time).
BASE_MODELS = {"Qwen/Qwen3-4B-Instruct-2507": 1.0, "Qwen/Qwen3-8B": 2.0}
GPU_IMAGES = {"H100": "hopper", "H200": "hopper", "B200": "blackwell"}
# Timeouts in hours before the base-model scale; scripts/launch_modal.sh prices exactly these caps.
CAP_HOURS = {"sft": 1.5, "sft-r4": 1.5, "merge": 0.5, "eval": 1.0, "upload-private": 0.5}
SCALED_STAGES = ("sft", "sft-r4", "eval")
SFT_CONFIGS = {"sft": "sft_qwen3_4b_lora.yaml", "sft-r4": "sft_qwen3_4b_lora_r4.yaml"}
SFT_OUTPUTS = {"sft": "comicloc-sft", "sft-r4": "comicloc-r4-sft"}
GRPO_STAGES = ("grpo-det", "grpo-wc", "grpo-det-r4", "grpo-wc-r4")

OUT = "/outputs"
EVAL_ROOT = "eval_r4"
MERGE_MARKER = "COMICLOC_MERGE_COMPLETE.json"
DEFAULT_SEEDS = "42,43,44"
# (report name, run_eval --eval-file inside the comicloc-scenes dataset); general_cap is the third benchmark.
SCENE_BENCHMARKS = (("eval", "eval.jsonl"), ("fresh_eval", "fresh_eval.jsonl"))
KEY_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "WHITECIRCLE_API_KEY", "OPENROUTER_API_KEY", "NEBIUS_API_KEY",
            "OPENAI_API_KEY", "WANDB_API_KEY", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")

REPO_ROOT = Path(__file__).resolve().parents[1]
RENDERED_CONFIGS = os.environ.get("COMICLOC_RENDERED_CONFIGS", str(REPO_ROOT / "configs"))
GPU = os.environ.get("COMICLOC_MODAL_GPU", "H200")
BASE_MODEL = os.environ.get("COMICLOC_BASE_MODEL", DEFAULT_BASE_MODEL)
if GPU not in GPU_IMAGES:
    raise RuntimeError(f"COMICLOC_MODAL_GPU must be one of {sorted(GPU_IMAGES)}, got {GPU!r}")
if BASE_MODEL not in BASE_MODELS:
    raise RuntimeError(f"COMICLOC_BASE_MODEL must be one of {sorted(BASE_MODELS)}, got {BASE_MODEL!r}")


def timeout_seconds(stage: str, base_model: str = BASE_MODEL) -> int:
    scale = BASE_MODELS[base_model] if stage in SCALED_STAGES else 1.0
    return int(CAP_HOURS[stage] * scale * 3600)


# --- Pure helpers (unit-tested without Modal) -----------------------------------------------------------------------


def volume_path(rel: str, root: str = OUT) -> Path:
    """`rel` (or `/outputs/rel`) as a path on the Volume; refuses empty, absolute-elsewhere and `..` paths."""
    rel = rel.strip()
    if rel.startswith(root + "/"):
        rel = rel[len(root) + 1:]
    if not rel or rel.startswith("/") or not re.fullmatch(r"[A-Za-z0-9._/-]+", rel):
        raise ValueError(f"expected a directory on the Volume like 'comicloc-r4-sft-merged', got {rel!r}")
    parts = Path(rel).parts
    if any(p in ("..", ".") for p in parts):
        raise ValueError(f"'..' and '.' are not allowed in Volume paths: {rel!r}")
    return Path(root, *parts)


def resolve_adapter_dir(path: Path) -> Path:
    """A PEFT adapter directory: `path` itself, else its highest-step checkpoint-* (the last epoch)."""
    if (path / "adapter_config.json").is_file():
        return path
    steps = []
    for child in path.glob("checkpoint-*") if path.is_dir() else ():
        suffix = child.name.removeprefix("checkpoint-")
        if suffix.isdigit() and (child / "adapter_config.json").is_file():
            steps.append((int(suffix), child))
    if not steps:
        raise FileNotFoundError(f"no PEFT adapter (adapter_config.json) in {path} or its checkpoint-* directories")
    return max(steps)[1]


def epoch_checkpoints(run_dir: Path) -> list[str]:
    """checkpoint-* directories holding an adapter, in step order (epoch 1, epoch 2 for save_strategy: epoch)."""
    found = []
    for child in run_dir.glob("checkpoint-*") if run_dir.is_dir() else ():
        suffix = child.name.removeprefix("checkpoint-")
        if suffix.isdigit() and (child / "adapter_config.json").is_file():
            found.append((int(suffix), str(child)))
    return [p for _, p in sorted(found)]


def check_model_dir(path: Path) -> None:
    """A full-weight directory must carry the merge marker; a bare adapter directory is accepted as-is."""
    if (path / "adapter_config.json").is_file():
        return
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"{path} holds neither config.json nor adapter_config.json")
    if not (path / MERGE_MARKER).is_file():
        raise RuntimeError(f"{path} has no {MERGE_MARKER}: an interrupted merge; rerun the merge stage")


def eval_tag(model: str, base_model: str = BASE_MODEL) -> str:
    if model == base_model:
        return "base"
    name = model.rstrip("/").split("/")[-1]
    return re.sub(r"[^A-Za-z0-9._-]", "-", name) or "model"


def eval_model_ref(model: str) -> str:
    """Hub ids pass through; Volume directories, written `/outputs/<dir>`, are validated."""
    if model.startswith(OUT + "/"):
        return str(volume_path(model))
    return model


def benchmark_commands(model: str, namespace: str, seeds: str, out_dir: Path, base_dir: Path | None) -> list[tuple[str, list[str]]]:
    """The three keyless benchmarks: (report name, argv). `base_dir` adds --compare-base where a base report exists."""
    if not namespace or namespace.startswith("<"):
        raise ValueError("HF_NAMESPACE is required to locate hf://datasets/<ns>/comicloc-scenes")
    commands = []
    for name, file in SCENE_BENCHMARKS:
        local_file = Path(OUT) / "eval_data" / file
        eval_source = str(local_file) if local_file.is_file() else f"hf://datasets/{namespace}/comicloc-scenes/{file}"
        argv = ["python3", "-m", "comicloc.eval.run_eval", "--model", model,
                "--eval-file", eval_source,
                "--seeds", seeds, "--output", str(out_dir / f"{name}.json")]
        if base_dir is not None and (base_dir / f"{name}.json").is_file():
            argv += ["--compare-base", str(base_dir / f"{name}.json")]
        commands.append((name, argv))
    argv = ["python3", "-m", "comicloc.eval.general_cap", "--model", model, "--seeds", seeds,
            "--output", str(out_dir / "general_cap.json")]
    if base_dir is not None and (base_dir / "general_cap.json").is_file():
        argv += ["--compare-base", str(base_dir / "general_cap.json")]
    commands.append(("general_cap", argv))
    return commands


def benchmark_ok(name: str, returncode: int) -> bool:
    # general_cap exits 2 after writing its report when the retention check fails: a result, not a crash.
    return returncode == 0 or (name == "general_cap" and returncode == 2)


def keyless_env(environ: dict[str, str]) -> dict[str, str]:
    env = {k: v for k, v in environ.items() if k not in KEY_VARS}
    env.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1", WANDB_DISABLED="true")
    return env


def _fmt(value: object) -> str:
    return f"{value:.4f}" if isinstance(value, (int, float)) else "n/a"


def model_card(repo_id: str, base_model: str, source_dir: str, eval_reports: dict[str, dict]) -> str:
    lines = [
        "---",
        "license: apache-2.0",
        f"base_model: {base_model}",
        "library_name: transformers",
        "tags: [comicloc, comic-localization, halo, lora-merged, grpo]",
        "---",
        "",
        f"# {repo_id.split('/')[-1]}",
        "",
        (f"ComicLoc-Agent round 4 checkpoint: LoRA SFT on comicloc-sft-v4 merged into `{base_model}`, trained with "
         f"Halo {HALO_VERSION}. Uploaded privately from the Modal Volume directory `{source_dir}`."),
        "",
        "## Keyless evaluation (seeds 42, 43, 44)",
        "",
    ]
    if not eval_reports:
        lines.append("No eval report was found on the Volume for this checkpoint.")
    else:
        lines += ["| benchmark | primary metric | mean | std |", "| --- | --- | --- | --- |"]
        for name, report in eval_reports.items():
            metric = report.get("primary_metric", "general_accuracy" if name == "general_cap" else "?")
            cell = (report.get("aggregate") or {}).get(metric) or {}
            mean = report.get("primary_mean", cell.get("mean"))
            std = report.get("primary_std", cell.get("std"))
            lines.append(f"| {name} | {metric} | {_fmt(mean)} | {_fmt(std)} |")
    lines += ["", "Benchmarks: `eval.jsonl` (135 scenes), `fresh_eval.jsonl` (25 scenes), `general_cap` (24 items).", ""]
    return "\n".join(lines)


# --- Modal resources ---------------------------------------------------------------------------------------------

app = modal.App("comicloc-agent")
volume = modal.Volume.from_name("comicloc-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")

COMMON_ENV = {
    "HF_HOME": f"{OUT}/hf",
    "HF_DATASETS_CACHE": "/tmp/hf_datasets",
    "HALO_IN_CONTAINER": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}

halo_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{GPU_IMAGES[GPU]}-{HALO_VERSION}")
    .entrypoint([])
    # The typing_extensions and aiohttp pins matter only on the legacy Image Builder (modal.md).
    .run_commands(f"pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo=={HALO_VERSION}'")
    .env({**COMMON_ENV, "PYTHONPATH": "/comicloc:/workspace", "HALO_ROOT": "/workspace", "HALO_DATA_ROOT": OUT,
          "CUDA_DEVICE_MAX_CONNECTIONS": "1"})
    .add_local_dir(REPO_ROOT / "comicloc", "/comicloc/comicloc")
    .add_local_dir(REPO_ROOT / "scripts", "/comicloc/scripts")
    .add_local_dir(RENDERED_CONFIGS, "/comicloc/configs")
)

# The vLLM image sets PYTHONPATH to its patch directories; keep them after /comicloc.
vllm_image = (
    modal.Image.from_registry(
        f"public.ecr.aws/whitecircle/halo:{VLLM_TAG}",
        setup_dockerfile_commands=[
            "RUN command -v python >/dev/null || ln -sf \"$(command -v python3)\" /usr/local/bin/python",
            "RUN (command -v uv >/dev/null && uv pip install --system --no-cache modal) || python3 -m pip install --no-cache-dir modal",
        ],
    )
    .entrypoint([])
    .env({**COMMON_ENV, "PYTHONPATH": "/comicloc:/opt/vllm_patches:/opt/nccl_compat",
          "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "WANDB_DISABLED": "true"})
    .add_local_dir(REPO_ROOT / "comicloc", "/comicloc/comicloc")
)

hub_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=1.8.0")


def _prepare_dirs() -> None:
    for d in (Path(OUT) / "hf", Path("/tmp/hf_datasets")):
        d.mkdir(parents=True, exist_ok=True)


@app.function(image=halo_image, gpu=GPU, volumes={OUT: volume}, secrets=[hf_secret],
              timeout=timeout_seconds("sft-r4"))
def train_sft(stage: str, base_model: str, dst: str = "") -> dict:
    import whitehalo as wh

    _prepare_dirs()
    out = volume_path(dst or SFT_OUTPUTS[stage])
    os.chdir("/workspace")
    result = wh.sft(
        wh.config_file(Path(f"/comicloc/configs/{SFT_CONFIGS[stage]}")),
        overrides=[
            wh.override("model_name_or_path", base_model),
            wh.override("output_dir", str(out)),
            wh.override("report_to", "none"),
        ],
    )
    volume.commit()
    return {"returncode": result.returncode, "output_dir": str(out), "checkpoints": epoch_checkpoints(out)}


@app.function(image=halo_image, volumes={OUT: volume}, secrets=[hf_secret], cpu=4.0, memory=32768,
              timeout=timeout_seconds("merge"))
def merge_adapter(adapter: str, dst: str) -> dict:
    volume.reload()  # see adapters other containers committed
    adapter_dir = resolve_adapter_dir(volume_path(adapter))
    final = volume_path(dst)
    if (final / MERGE_MARKER).is_file():
        return {"skipped": True, "output_dir": str(final), "marker": json.loads((final / MERGE_MARKER).read_text())}
    _prepare_dirs()
    staging = Path("/tmp/comicloc-merge") / final.name
    shutil.rmtree(staging, ignore_errors=True)
    staging.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["halo", "run", "merge-peft-adapters", "--adapter_dir", str(adapter_dir),
                    "--output_dir", str(staging), "--streaming"], cwd="/workspace", check=True)
    shards = sorted(p.name for p in staging.glob("*.safetensors"))
    if not (staging / "config.json").is_file() or not shards:
        raise RuntimeError(f"merge produced no config.json/safetensors in {staging}")
    if final.exists():  # an earlier copy without the marker: interrupted, never consumed
        shutil.rmtree(final)
    shutil.copytree(staging, final)
    adapter_cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    marker = {"adapter_dir": str(adapter_dir), "base_model": adapter_cfg.get("base_model_name_or_path"),
              "files": sorted(p.name for p in final.iterdir())}
    (final / MERGE_MARKER).write_text(json.dumps(marker, indent=2))  # written last: the directory is complete
    volume.commit()
    shutil.rmtree(staging, ignore_errors=True)
    return {"skipped": False, "output_dir": str(final), "marker": marker}


@app.function(image=vllm_image, gpu=GPU, volumes={OUT: volume}, timeout=timeout_seconds("eval"))  # no secrets: keyless
def run_benchmarks(model: str, namespace: str, seeds: str = DEFAULT_SEEDS, tag: str = "") -> dict:
    volume.reload()
    _prepare_dirs()
    ref = eval_model_ref(model)
    if ref.startswith(OUT + "/"):
        check_model_dir(Path(ref))
    tag = tag or eval_tag(model)
    out_dir = Path(OUT) / EVAL_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = None if tag == "base" else Path(OUT) / EVAL_ROOT / "base"
    env = keyless_env(dict(os.environ))
    results = {}
    for name, argv in benchmark_commands(ref, namespace, seeds, out_dir, base_dir):
        print("+ " + " ".join(argv), flush=True)
        rc = subprocess.run(argv, cwd="/comicloc", env=env, check=False).returncode
        results[name] = {"returncode": rc, "ok": benchmark_ok(name, rc), "report": str(out_dir / f"{name}.json")}
    volume.commit()
    return {"tag": tag, "out_dir": str(out_dir), "results": results}


@app.function(image=hub_image, volumes={OUT: volume}, secrets=[hf_secret], cpu=2.0, memory=8192,
              timeout=timeout_seconds("upload-private"))
def upload_private(model_dir: str, repo_id: str, base_model: str, tag: str = "") -> dict:
    from huggingface_hub import HfApi

    volume.reload()
    path = volume_path(model_dir)
    if not (path / MERGE_MARKER).is_file():
        raise RuntimeError(f"{path} has no {MERGE_MARKER}; only a completed merge is uploaded")
    reports = {}
    eval_dir = Path(OUT) / EVAL_ROOT / (tag or path.name)
    for name in ("eval", "fresh_eval", "general_cap"):
        if (eval_dir / f"{name}.json").is_file():
            reports[name] = json.loads((eval_dir / f"{name}.json").read_text())
    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    if not api.model_info(repo_id).private:
        raise RuntimeError(f"{repo_id} already exists and is PUBLIC; refusing to upload. Make it private first.")
    api.upload_folder(folder_path=str(path), repo_id=repo_id, repo_type="model", ignore_patterns=[MERGE_MARKER],
                      commit_message="ComicLoc-Agent round 4 checkpoint")
    api.upload_file(path_or_fileobj=model_card(repo_id, base_model, str(path), reports).encode(),
                    path_in_repo="README.md", repo_id=repo_id, repo_type="model", commit_message="Model card")
    return {"repo_id": repo_id, "private": True, "eval_reports": sorted(reports)}


@app.local_entrypoint()
def main(stage: str = "sft-r4", gpu: str = GPU, base_model: str = BASE_MODEL, adapter: str = "", dst: str = "",
         model: str = "", namespace: str = "", seeds: str = DEFAULT_SEEDS, tag: str = "", repo_id: str = "") -> None:
    if gpu != GPU or base_model != BASE_MODEL:
        raise SystemExit(
            f"--gpu {gpu} / --base-model {base_model} must match COMICLOC_MODAL_GPU={GPU} / COMICLOC_BASE_MODEL="
            f"{BASE_MODEL}: Modal fixes the GPU and timeouts at import. Launch through scripts/launch_modal.sh."
        )
    if stage in SFT_CONFIGS:
        res = train_sft.remote(stage, base_model, dst)
        print(json.dumps(res, indent=2))
        if res["returncode"] != 0:
            raise SystemExit(res["returncode"])
        if stage == "sft-r4" and len(res["checkpoints"]) < 2:
            raise SystemExit(f"expected epoch-1 and epoch-2 adapters, found {res['checkpoints']}")
    elif stage == "merge":
        if not adapter or not dst:
            raise SystemExit("merge needs --adapter <dir on the Volume> and --dst <new dir on the Volume>")
        print(json.dumps(merge_adapter.remote(adapter, dst), indent=2))
    elif stage == "eval":
        res = run_benchmarks.remote(model or base_model, namespace, seeds, tag)
        print(json.dumps(res, indent=2))
        failed = [n for n, r in res["results"].items() if not r["ok"]]
        if failed:
            raise SystemExit(f"benchmarks failed: {failed}")
    elif stage == "upload-private":
        if not model or not repo_id:
            raise SystemExit("upload-private needs --model <merged dir on the Volume> and --repo-id <ns>/<name>")
        print(json.dumps(upload_private.remote(model, repo_id, base_model, tag), indent=2))
    elif stage in GRPO_STAGES:
        raise SystemExit(
            f"{stage} is not a Modal stage: Halo 1.3.0 rendezvous is IPv4-only but Modal i6pn is IPv6-only, and "
            "human-docs/modal.md has no environmental GRPO recipe. Use scripts/launch_hf_jobs.sh."
        )
    else:
        raise SystemExit(f"unknown stage {stage}")
