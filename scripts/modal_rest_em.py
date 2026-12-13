"""Modal 1x H200 On-Policy ReST-EM stages for ComicLoc-Agent Round 4.

Shares the ``comicloc-runs`` v2 Modal Volume, ``huggingface-secret``, and the exact cached Halo 1.3.0
Hopper/vLLM image definitions from ``scripts/modal_app.py`` so container startup is fast.

Stages:
  1. ``rollouts``: 1x H200 vLLM batched Best-of-K rollout generation on leak-checked train scenes
     (``/outputs/rest_em/train_scenes.jsonl``) -> ``/outputs/rest_em/<tag>/rollouts.jsonl`` (resume-safe).
  2. ``train``:    1x H200 Halo 1.3.0 LoRA-64 low-LR refinement (``configs/sft_qwen3_4b_rest_em_r4.yaml``)
     from ``--init-model`` (merged Volume dir or HF repo) on ``--dataset`` -> ``/outputs/<dst>``.

Merge and keyless 3-benchmark evaluation then reuse ``scripts/launch_modal.sh merge`` and ``eval``.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

HALO_VERSION = "1.3.0"
VLLM_TAG = f"vllm-0.32.0-{HALO_VERSION}"
GPU = os.environ.get("COMICLOC_MODAL_GPU", "H200")
GPU_IMAGES = {"H100": "hopper", "H200": "hopper", "B200": "blackwell"}
if GPU not in GPU_IMAGES:
    raise RuntimeError(f"COMICLOC_MODAL_GPU must be one of {sorted(GPU_IMAGES)}, got {GPU!r}")

OUT = "/outputs"
DEFAULT_TRAIN_SCENES = f"{OUT}/rest_em/train_scenes.jsonl"
DEFAULT_SEEDS = "101,102,103,104,105,106"

COMMON_ENV = {
    "HF_HOME": f"{OUT}/hf",
    "HF_DATASETS_CACHE": "/tmp/hf_datasets",
    "HALO_IN_CONTAINER": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}

app = modal.App("comicloc-rest-em")
volume = modal.Volume.from_name("comicloc-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")

halo_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{GPU_IMAGES[GPU]}-{HALO_VERSION}")
    .entrypoint([])
    .run_commands(f"pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo=={HALO_VERSION}'")
    .env({**COMMON_ENV, "PYTHONPATH": "/comicloc:/workspace", "HALO_ROOT": "/workspace", "HALO_DATA_ROOT": OUT,
          "CUDA_DEVICE_MAX_CONNECTIONS": "1"})
    .add_local_dir(REPO_ROOT / "comicloc", "/comicloc/comicloc")
    .add_local_dir(REPO_ROOT / "scripts", "/comicloc/scripts")
    .add_local_dir(REPO_ROOT / "configs", "/comicloc/configs")
)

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
          "HF_HUB_DISABLE_TELEMETRY": "1", "WANDB_DISABLED": "true"})
    .add_local_dir(REPO_ROOT / "comicloc", "/comicloc/comicloc")
)


def parse_seeds(seeds_csv: str) -> list[int]:
    out = [int(s.strip()) for s in seeds_csv.split(",") if s.strip()]
    if not out:
        raise ValueError("seeds must not be empty")
    return out


def render_rest_em_config(template_text: str, dataset_repo: str) -> str:
    if "HF_NAMESPACE/comicloc-rest-em-v4" not in template_text:
        raise ValueError("config template missing HF_NAMESPACE/comicloc-rest-em-v4 placeholder")
    return template_text.replace("HF_NAMESPACE/comicloc-rest-em-v4", dataset_repo)


def _epoch_checkpoints(out_dir: Path) -> list[str]:
    if not out_dir.is_dir():
        return []
    return sorted(
        (p.name for p in out_dir.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")),
        key=lambda n: int(n.split("-")[-1]) if n.split("-")[-1].isdigit() else 0,
    )


@app.function(image=vllm_image, gpu=GPU, volumes={OUT: volume}, secrets=[hf_secret], timeout=5400)
def generate_rollouts(
    model: str,
    tag: str,
    train_scenes_path: str = DEFAULT_TRAIN_SCENES,
    seeds_csv: str = DEFAULT_SEEDS,
    temperature: float = 0.8,
    top_p: float = 0.9,
    max_turns: int = 6,
    max_new_tokens: int = 1536,
    limit: int = 0,
) -> dict:
    from comicloc.eval.backends import HFBackend
    from comicloc.eval.harness import resolve_contract, run_conversations
    from comicloc.pipeline.distill_r4 import passes_gate, score_rollout
    from comicloc.pipeline.rest_em import REST_EM_GATE
    from comicloc.schema import ComicScene

    volume.reload()
    for d in (Path(OUT) / "hf", Path("/tmp/hf_datasets")):
        d.mkdir(parents=True, exist_ok=True)

    scenes_file = Path(train_scenes_path)
    if not scenes_file.is_file():
        raise FileNotFoundError(f"train scenes file missing on volume: {scenes_file}")
    scenes = [ComicScene.from_dict(json.loads(line)) for line in scenes_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    bad = [s.scene_id for s in scenes if s.split != "train"]
    if bad:
        raise RuntimeError(f"refusing non-train scenes in rollouts: {bad[:5]}")
    if limit > 0:
        scenes = scenes[:limit]

    out_file = Path(OUT) / "rest_em" / tag / "rollouts.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    done: set[tuple[str, int]] = set()
    if out_file.is_file():
        with out_file.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                    done.add((str(rec["scene_id"]), int(rec["seed"])))
                except (json.JSONDecodeError, KeyError, ValueError):
                    continue

    seeds = parse_seeds(seeds_csv)
    print(f"[rest-em] loading vLLM model={model} scenes={len(scenes)} seeds={seeds} already_done={len(done)}", flush=True)

    class _LongCtxVLLMBackend(HFBackend):
        def _init_vllm(self) -> None:
            from vllm import LLM  # type: ignore

            self._lora = None
            self.llm = LLM(model=self.model_id, trust_remote_code=True, max_model_len=16384)

    backend = _LongCtxVLLMBackend(
        model=model,
        engine="vllm",
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
    )
    contract = resolve_contract("env")

    total_written = 0
    total_passing = 0
    t0 = time.time()
    for seed in seeds:
        todo = [s for s in scenes if (s.scene_id, seed) not in done]
        if not todo:
            print(f"[rest-em] seed={seed} already complete ({len(scenes)} scenes), skipping", flush=True)
            continue
        ts = time.time()
        convs = run_conversations(backend, todo, seed, max_turns=max_turns, contract=contract)
        seed_pass = 0
        with out_file.open("a", encoding="utf-8") as fh:
            for scene, conv in zip(todo, convs):
                r = score_rollout(scene, conv, seed, max_turns=max_turns)
                ok = passes_gate(r, REST_EM_GATE)
                seed_pass += int(ok)
                rec = asdict(r)
                rec["source_model"] = tag
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done.add((scene.scene_id, seed))
        volume.commit()
        total_written += len(todo)
        total_passing += seed_pass
        print(
            f"[rest-em] seed={seed} done in {time.time() - ts:.1f}s: {len(todo)} scenes, "
            f"{seed_pass} passed REST_EM_GATE ({100.0 * seed_pass / max(1, len(todo)):.1f}%)",
            flush=True,
        )

    return {
        "tag": tag,
        "model": model,
        "scenes": len(scenes),
        "seeds": seeds,
        "written_this_run": total_written,
        "passing_this_run": total_passing,
        "elapsed_s": round(time.time() - t0, 1),
        "rollouts_path": str(out_file),
    }


@app.function(image=halo_image, gpu=GPU, volumes={OUT: volume}, secrets=[hf_secret], timeout=5400)
def train_rest_em(
    init_model: str,
    dataset: str,
    dst: str,
    learning_rate: float = 2.5e-5,
    num_train_epochs: float = 2.0,
) -> dict:
    import whitehalo as wh

    volume.reload()
    for d in (Path(OUT) / "hf", Path("/tmp/hf_datasets")):
        d.mkdir(parents=True, exist_ok=True)

    template = Path("/comicloc/configs/sft_qwen3_4b_rest_em_r4.yaml").read_text(encoding="utf-8")
    rendered_cfg = Path("/tmp/sft_rest_em_rendered.yaml")
    rendered_cfg.write_text(render_rest_em_config(template, dataset), encoding="utf-8")

    out_dir = Path(OUT) / dst.lstrip("/")
    os.chdir("/workspace")
    result = wh.sft(
        wh.config_file(rendered_cfg),
        overrides=[
            wh.override("model_name_or_path", init_model),
            wh.override("output_dir", str(out_dir)),
            wh.override("learning_rate", str(learning_rate)),
            wh.override("num_train_epochs", str(num_train_epochs)),
            wh.override("report_to", "none"),
        ],
    )
    volume.commit()
    return {
        "returncode": result.returncode,
        "init_model": init_model,
        "dataset": dataset,
        "output_dir": str(out_dir),
        "checkpoints": _epoch_checkpoints(out_dir),
    }


@app.function(image=halo_image, gpu=GPU, volumes={OUT: volume}, secrets=[hf_secret], timeout=5400)
def train_dpo(
    init_model: str,
    dataset: str,
    dst: str,
    learning_rate: float = 1.5e-5,
    beta: float = 0.1,
    num_train_epochs: float = 2.0,
    full_finetune: bool = False,
    rpo_alpha: float = 0.0,
    lora_r: int = 64,
) -> dict:
    import torch
    from datasets import Dataset, load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    volume.reload()
    for d in (Path(OUT) / "hf", Path("/tmp/hf_datasets")):
        d.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(init_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw = load_dataset(dataset)

    def _render_split(ds):
        rendered = []
        for row in ds:
            prompt_msgs = row["prompt"]
            tools = row.get("tools") or None
            prompt_str = tokenizer.apply_chat_template(
                prompt_msgs, tools=tools, tokenize=False, add_generation_prompt=True
            )
            chosen_full = tokenizer.apply_chat_template(
                prompt_msgs + row["chosen"], tools=tools, tokenize=False, add_generation_prompt=False
            )
            rejected_full = tokenizer.apply_chat_template(
                prompt_msgs + row["rejected"], tools=tools, tokenize=False, add_generation_prompt=False
            )
            if not chosen_full.startswith(prompt_str) or not rejected_full.startswith(prompt_str):
                # Fallback: strip prompt rendered without generation prompt
                p0 = tokenizer.apply_chat_template(prompt_msgs, tools=tools, tokenize=False, add_generation_prompt=False)
                if chosen_full.startswith(p0) and rejected_full.startswith(p0):
                    prompt_str = p0
                else:
                    continue
            chosen_str = chosen_full[len(prompt_str) :]
            rejected_str = rejected_full[len(prompt_str) :]
            if not chosen_str.strip() or not rejected_str.strip():
                continue
            rendered.append({"prompt": prompt_str, "chosen": chosen_str, "rejected": rejected_str})
        return Dataset.from_list(rendered)

    train_ds = _render_split(raw["train"])
    eval_ds = _render_split(raw["test"]) if "test" in raw else None
    print(
        f"[dpo] rendered train={len(train_ds)} eval={len(eval_ds) if eval_ds else 0} pairs "
        f"(full_finetune={full_finetune}, rpo_alpha={rpo_alpha}, beta={beta}, lr={learning_rate})",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        init_model,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    if full_finetune:
        ref_model = AutoModelForCausalLM.from_pretrained(
            init_model,
            dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        peft_cfg = None
    else:
        ref_model = None
        peft_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
    out_dir = Path(OUT) / dst.lstrip("/")
    dpo_kwargs: dict[str, Any] = dict(
        output_dir=str(out_dir),
        beta=beta,
        loss_type="sigmoid",
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True,
        max_length=6144,
        eval_strategy="epoch" if eval_ds is not None else "no",
        save_strategy="epoch",
        save_total_limit=2,
        save_only_model=True,
        logging_steps=1,
        logging_first_step=True,
        report_to="none",
        dataloader_num_workers=2,
    )
    if rpo_alpha > 0.0:
        dpo_fields = getattr(DPOConfig, "__dataclass_fields__", {})
        if "rpo_alpha" in dpo_fields:
            dpo_kwargs["rpo_alpha"] = rpo_alpha
        elif "loss_weights" in dpo_fields:
            dpo_kwargs["loss_type"] = ["sigmoid", "sft"]
            dpo_kwargs["loss_weights"] = [1.0, float(rpo_alpha)]
        else:
            print(f"[dpo] note: TRL DPOConfig has neither rpo_alpha nor loss_weights; using pure sigmoid DPO", flush=True)
    dpo_args = DPOConfig(**dpo_kwargs)
    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=dpo_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_cfg,
    )
    trainer.train()
    ckpts = _epoch_checkpoints(out_dir)
    if full_finetune:
        for name in ckpts:
            cdir = out_dir / name
            marker = {
                "full_finetune": True,
                "init_model": init_model,
                "dataset": dataset,
                "files": sorted(p.name for p in cdir.iterdir()),
            }
            (cdir / "COMICLOC_MERGE_COMPLETE.json").write_text(json.dumps(marker, indent=2))
    volume.commit()
    return {
        "returncode": 0,
        "init_model": init_model,
        "dataset": dataset,
        "full_finetune": full_finetune,
        "rpo_alpha": rpo_alpha,
        "train_pairs": len(train_ds),
        "eval_pairs": len(eval_ds) if eval_ds is not None else 0,
        "output_dir": str(out_dir),
        "checkpoints": ckpts,
    }


@app.function(image=halo_image, volumes={OUT: volume}, cpu=4.0, memory=32768, timeout=1800)
def soup_models(model_a: str, model_b: str, dst: str, alpha: float = 0.5) -> dict:
    import shutil
    import torch
    from safetensors.torch import load_file, save_file

    volume.reload()
    dir_a = Path(model_a)
    dir_b = Path(model_b)
    final = Path(OUT) / dst.lstrip("/")
    marker_name = "COMICLOC_MERGE_COMPLETE.json"
    if (final / marker_name).is_file():
        return {"skipped": True, "output_dir": str(final), "marker": json.loads((final / marker_name).read_text())}

    staging = Path("/tmp/comicloc-soup") / final.name
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)

    for p in sorted(dir_a.iterdir()):
        if p.name == marker_name or p.suffix == ".safetensors":
            continue
        if p.is_file():
            shutil.copy2(p, staging / p.name)
        elif p.is_dir():
            shutil.copytree(p, staging / p.name)

    shards_a = sorted(p.name for p in dir_a.glob("*.safetensors"))
    shards_b = sorted(p.name for p in dir_b.glob("*.safetensors"))
    if not shards_a or shards_a != shards_b:
        raise RuntimeError(f"safetensors shard mismatch: {shards_a} vs {shards_b}")

    n_tensors = 0
    for shard in shards_a:
        ta = load_file(str(dir_a / shard), device="cpu")
        tb = load_file(str(dir_b / shard), device="cpu")
        if set(ta.keys()) != set(tb.keys()):
            raise RuntimeError(f"tensor key mismatch in {shard}")
        blended = {}
        for k, va in ta.items():
            vb = tb[k]
            if va.is_floating_point():
                blended[k] = (alpha * va.float() + (1.0 - alpha) * vb.float()).to(va.dtype)
            else:
                blended[k] = va
            n_tensors += 1
        save_file(blended, str(staging / shard), metadata={"format": "pt"})
        del ta, tb, blended

    if final.exists():
        shutil.rmtree(final)
    shutil.copytree(staging, final)
    marker = {
        "soup": {"model_a": str(dir_a), "model_b": str(dir_b), "alpha": alpha},
        "tensors": n_tensors,
        "files": sorted(p.name for p in final.iterdir()),
    }
    (final / marker_name).write_text(json.dumps(marker, indent=2))
    volume.commit()
    shutil.rmtree(staging, ignore_errors=True)
    return {"skipped": False, "output_dir": str(final), "marker": marker}


@app.local_entrypoint()
def main(
    stage: str = "rollouts",
    model: str = "",
    tag: str = "r4_sft",
    train_scenes: str = DEFAULT_TRAIN_SCENES,
    seeds: str = DEFAULT_SEEDS,
    temperature: float = 0.8,
    top_p: float = 0.9,
    max_turns: int = 6,
    limit: int = 0,
    init_model: str = "",
    dataset: str = "",
    dst: str = "",
    lr: float = 2.5e-5,
    beta: float = 0.1,
    epochs: float = 2.0,
    full_finetune: bool = False,
    rpo_alpha: float = 0.0,
    lora_r: int = 64,
    model_a: str = "",
    model_b: str = "",
    alpha: float = 0.5,
) -> None:
    if stage == "rollouts":
        if not model:
            raise SystemExit("rollouts requires --model (/outputs/<merged_dir> or HF repo ID)")
        res = generate_rollouts.remote(
            model=model,
            tag=tag,
            train_scenes_path=train_scenes,
            seeds_csv=seeds,
            temperature=temperature,
            top_p=top_p,
            max_turns=max_turns,
            limit=limit,
        )
        print(json.dumps(res, indent=2))
    elif stage == "train":
        if not init_model or not dataset or not dst:
            raise SystemExit("train requires --init-model, --dataset, and --dst")
        res = train_rest_em.remote(
            init_model=init_model,
            dataset=dataset,
            dst=dst,
            learning_rate=lr,
            num_train_epochs=epochs,
        )
        print(json.dumps(res, indent=2))
        if res["returncode"] != 0:
            raise SystemExit(res["returncode"])
    elif stage == "dpo":
        if not init_model or not dataset or not dst:
            raise SystemExit("dpo requires --init-model, --dataset, and --dst")
        res = train_dpo.remote(
            init_model=init_model,
            dataset=dataset,
            dst=dst,
            learning_rate=lr,
            beta=beta,
            num_train_epochs=epochs,
            full_finetune=full_finetune,
            rpo_alpha=rpo_alpha,
            lora_r=lora_r,
        )
        print(json.dumps(res, indent=2))
        if res["returncode"] != 0:
            raise SystemExit(res["returncode"])
    elif stage == "soup":
        if not model_a or not model_b or not dst:
            raise SystemExit("soup requires --model-a, --model-b, and --dst")
        res = soup_models.remote(model_a=model_a, model_b=model_b, dst=dst, alpha=alpha)
        print(json.dumps(res, indent=2))
    else:
        raise SystemExit(f"unknown stage {stage!r} (expected rollouts | train | dpo | soup)")
