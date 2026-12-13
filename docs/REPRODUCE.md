# Reproducing the judged R4 checkpoint

This guide covers every step that produced `Sinanxv/comicloc-qwen3-4b-r4-champion`, the checkpoint the judges score.
It also says which steps can be rerun, which only have records, and which settings nobody saved. The driver is
`scripts/reproduce_r4.sh`. It is a dry run by default and runs at most one stage per `--execute`.

Every fact below carries one of these labels:

- **Verified**: rerun offline from saved inputs with byte-identical output.
- **Recorded**: read from a saved manifest, eval report, config or code path. Not rerun.
- **Reconstructed**: assembled from configs and launchers because the exact command was not saved.
- **Unrecorded**: no saved evidence shows it. The driver refuses to guess.

## Lineage

```text
Qwen/Qwen3-4B-Instruct-2507
 ├─ R2 (HF Jobs, RTX 6000 PRO) ── Halo SFT, configs/sft_qwen3_4b_lora_r2.yaml, epoch-2 adapter merged
 │                              └─ Halo environmental GRPO, configs/grpo_env_qwen3_4b_whitecircle_r2.yaml, step 40 merged
 │                                 = Sinanxv/comicloc-qwen3-4b ("R2 champion", held-out 0.6276)
 │
 ├─ R4 SFT ep1 (Halo SFT, comicloc-sft-v4) ─ rollout source
 │
 ├─ R4 WC ReST-EM (Halo SFT on comicloc-rest-em-v4-wc) ── initialized from R2
 │     └─ merged checkpoint 74 (epoch 2) ─ DPO iter-2 (TRL, comicloc-dpo-v4-iter2-wc) ─ merged ─┐
 │                                                                                                 ├─ 50/50 bf16 soup
 └─ R2 champion ─ DPO iter-1 (TRL, comicloc-dpo-v4-wc, 2 epochs) ─ epoch-2 merged ─────────────────┘   = R4
```

R4 is an equal-weight average of DPO iter-1 epoch 2 and DPO iter-2 epoch 1. The soup is
`/outputs/comicloc-r4-soup-dpo-i1-i2` on the Modal Volume and `Sinanxv/comicloc-qwen3-4b-r4-champion` on the Hub.
Its private Hub revision is `38d4c467cc9c7b90fa83f996e54f9d46747da207`. Both weight shards were downloaded from this revision for the MLX benchmark.

## What ran where

| Step | Code that ran | Trainer | Hardware | Status |
|---|---|---|---|---|
| R2 SFT | `whitehalo launch sft` with `configs/sft_qwen3_4b_lora_r2.yaml` | Halo `scripts/training/sft.py` | HF Jobs, 1x RTX 6000 PRO | Reconstructed |
| R2 GRPO | `scripts/train_comicloc_env_grpo.py` with `configs/grpo_env_qwen3_4b_whitecircle_r2.yaml` | Halo `grpo/environmental` + ComicLoc env | HF Jobs, two single-GPU jobs | Reconstructed |
| R4 SFT | `scripts/launch_modal.sh sft-r4` → `scripts/modal_app.py::train_sft` | Halo SFT via `whitehalo.sft` | Modal 1x H200 | Recorded |
| Rollouts | `scripts/modal_rest_em.py --stage rollouts` | vLLM in `halo:vllm-0.32.0-1.3.0` | Modal 1x H200 | Recorded |
| ReST-EM | `scripts/modal_rest_em.py --stage train`, `configs/sft_qwen3_4b_rest_em_r4.yaml` | Halo SFT via `whitehalo.sft` | Modal 1x H200 | Recorded |
| DPO iter-1, iter-2 | `scripts/modal_rest_em.py --stage dpo` (`train_dpo`) | **TRL `DPOTrainer`**, run inside the Halo image | Modal 1x H200 | Recorded |
| Merge | `scripts/launch_modal.sh merge` | `halo run merge-peft-adapters --streaming` | Modal CPU | Recorded |
| Soup | `scripts/modal_rest_em.py --stage soup` (`soup_models`) | ComicLoc code, safetensors average | Modal CPU | Recorded |
| Eval | `scripts/launch_modal.sh eval`; public form `scripts/run_full_eval.sh` | `comicloc.eval.run_eval`, keyless | Modal 1x H200 | Recorded |

### Correcting the attribution

The draft model card, `SUBMISSION.md`, `submission.yaml` and the earlier version of
`configs/dpo_qwen3_4b_wc_r4.yaml` say the DPO stage ran Halo's `scripts/training/preference/dpo.py`. It did not.
`train_dpo` imports `trl.DPOConfig` and `trl.DPOTrainer`, renders the pairs with the init model's chat template,
and hard-codes the TRL settings. No code reads `configs/dpo_qwen3_4b_wc_r4.yaml`. That file is now a record of the
settings, and `scripts/reproduce_r4.sh verify` fails if any of them drifts from `train_dpo`. Halo supplied the
container image, the SFT trainer used for R4 SFT and ReST-EM, the environmental GRPO trainer used in R2, and the
adapter merge tool. The ComicLoc environment, rewards, data builders, filters, DPO pair builder and soup are this
project's own code.

## Environment

- **Images (Recorded)**: `public.ecr.aws/whitecircle/halo:hopper-1.3.0` for training and merging on H200, and
  `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` for rollouts and eval. The images were referenced by tag, with
  `pip install --upgrade 'whitehalo==1.3.0' 'typing_extensions>=4.14' 'aiohttp>=3.12'` added at Modal build time.
  R2 used `halo:blackwell-1.3.0` on HF Jobs.
- **Unrecorded**: the image digests and the TRL, transformers, PEFT, vLLM and torch versions inside them. A tag can
  be rebuilt, so the same tag today may hold different libraries.
- **Halo source**: the project plan names `d18283633f241412d888c2d9a3c3858698be38bd` as the setup parent for Halo
  1.3.0. `competition_draft/submission.yaml` records `base_commit: db5cca3f2f529557a50dc9c76d116469dfbbdb32`, which
  is the local `../halo-competition` checkout that `scripts/verify_submission.py` validates configs against.
  Nothing saved shows which commit the 1.3.0 images were built from. The parent must reconcile these before
  publishing.
- **Tools**: `modal` CLI with `modal setup`, `hf` from `huggingface_hub>=1.8.0` with read access to the private
  repos while they stay private, Python 3.10+ with this repo's dependencies, and `datasets` for staging.
- **Secrets**: a Modal secret `huggingface-secret` holding `HF_TOKEN`. The R4 training stages need no White Circle,
  OpenAI or OpenRouter keys, because they read frozen datasets. Eval needs no key.

## Frozen inputs

| Input | Pin | Source of the pin |
|---|---|---|
| Held-out eval, 135 scenes | canonical sha256 `f3249dc837614648…` (file sha256 `a24262f7…`) | every R4 eval report, `comicloc.pipeline.distill_r4.EXPECTED_EVAL_SHA` |
| Fresh eval, 25 scenes | canonical `53b4ab08…` (file sha256 `afb0fa91…`) | the same |
| `Sinanxv/comicloc-sft-v4` | `557561770f30ccce31edba1e48bcc8a372a7cf45` | `data/built-r4/distill_manifest.json` |
| `Sinanxv/comicloc-rest-em-v4-wc` | `e855d3d54a61ef127f06b64177c5a61a1640c376` | `data/built-r4/rest_em_pooled_r4_wc_manifest.json` |
| `Sinanxv/comicloc-dpo-v4-wc` | `73f67fc5f563a33f6b411d70143259fa3fa9ef74` | `data/built-r4/dpo_wc_r4_manifest.json` |
| `Sinanxv/comicloc-dpo-v4-iter2-wc` | `ff04d6ec8e1ea6ecc8bb06a17896f58685a3c617` | `data/built-r4/dpo_wc_iter2_r4_manifest.json` |
| `Sinanxv/comicloc-qwen3-4b` (R2 init) | `3030ba075e4d7178bc7f04c33e6f255cc88b7d86` | pinned Hub snapshot for replay |

The training code loads Hub datasets without a revision: Halo's loader has no revision field, and `train_dpo` calls
`load_dataset(name)`. The original runs therefore read whatever the Hub held then. The driver closes this gap. It
downloads each dataset at its pinned revision, writes `inputs.sha256`, and copies everything to a fresh Volume
prefix (`/outputs/r4_repro/` by default). Training then reads the staged copies. No command depends on an existing
private Volume directory. One exception remains: `launch_modal.sh sft-r4` renders `HF_NAMESPACE/comicloc-sft-v4`
into the Halo config, so it reads the Hub head.

### Verified: the DPO pair sets rebuild exactly

`bash scripts/reproduce_r4.sh rebuild-data --execute` runs offline with no keys. It rebuilt these files
byte-for-byte on 13 December 2026:

- `train_scenes.jsonl` (713 scenes), from the frozen repo data via `comicloc.pipeline.rest_em prepare-scenes`.
- `comicloc-dpo-v4-wc`: 413 train and 43 test pairs, the same counts and pair types as its manifest. Built with
  `comicloc.pipeline.dpo_r4` from rollouts `r2_wc40` and `r4_sft_ep1`.
- `comicloc-dpo-v4-iter2-wc`: 660 train and 86 test pairs. Built from `r2_wc40`, `r4_sft_ep1` and `r4_dpo_wc_ep2`
  with `--include-sfx-pairs`.

Both DPO builds read their White Circle verdicts only from the cache `pooled_r4_pure/wc_cache.jsonl`, with policy
`8172f538-6a62-40fb-8602-ed9e4aceea8b`. The cache `pooled_r4/wc_cache.jsonl` gives different counts (452 and 743
pairs). The manifests do not name the rollout files or the cache. The byte match identifies them.

### Restore the saved inputs

From the project root, run the following in a Python environment with huggingface_hub, NumPy and PyYAML. Access to the private datasets requires an authenticated Hub session during staging. The evaluation command itself uses no token.

```bash
python3 scripts/restore_reports.py
python3 scripts/restore_inputs.py --replay
```

The first command checks the original bytes of all 120 compressed reports in evidence/. The second restores the scene splits and optionally the 11,408 rollouts, verdict hashes and comparison files from Sinanxv/comicloc-r4-replay at commit 629111979f7c0b1aa49425fca9c2363626349427. Every file is checked against data/built-r4/replay_hashes.json. Training logs for the eight original checkpoints are summarized in data/built-r4/training_evidence.json.

## Steps

Run from the repository root. Every command is a dry run until you add `--execute`.

```bash
bash scripts/reproduce_r4.sh                 # print the whole plan without launching anything
bash scripts/reproduce_r4.sh verify          # local checks, free
bash scripts/reproduce_r4.sh rebuild-data --execute   # optional; after restoring the replay files

export HF_NAMESPACE=Sinanxv COMICLOC_REPRO_PREFIX=r4_repro
bash scripts/reproduce_r4.sh stage-inputs --execute   # pinned downloads + Volume upload, no GPU

bash scripts/reproduce_r4.sh restem --execute
bash scripts/reproduce_r4.sh merge --adapter r4_repro/comicloc-r4-rest-em-wc/checkpoint-74 \
  --dst r4_repro/comicloc-r4-rest-em-wc-ep2-merged --execute

bash scripts/reproduce_r4.sh dpo1 --execute
bash scripts/reproduce_r4.sh merge --adapter r4_repro/comicloc-r4-dpo-wc/checkpoint-104 \
  --dst r4_repro/comicloc-r4-dpo-wc-ep2-merged --execute

export R4_DPO2_INIT=/outputs/r4_repro/comicloc-r4-rest-em-wc-ep2-merged R4_DPO2_EPOCHS=2
bash scripts/reproduce_r4.sh dpo2 --execute
bash scripts/reproduce_r4.sh merge --adapter r4_repro/comicloc-r4-dpo-iter2/checkpoint-83 \
  --dst r4_repro/comicloc-r4-dpo-iter2-merged --execute

bash scripts/reproduce_r4.sh soup --execute
bash scripts/reproduce_r4.sh eval --execute
bash scripts/launch_modal.sh sync-eval --execute
bash scripts/reproduce_r4.sh compare --report "${TMPDIR:-/tmp}/comicloc-eval_r4/eval_r4/repro_r4_soup/eval.json"
```

Keep the two-epoch schedule for both DPO runs. The second run finished at step 166, but the selected parent was checkpoint 83. Ending training after one epoch would change the cosine schedule.

Retraining R2 is optional and costs the most. `bash scripts/reproduce_r4.sh r2` prints the reconstructed commands
and never executes. Its GRPO reward calls the live White Circle API, so a rerun cannot replay the original rewards.
The practical route uses the published R2 checkpoint. The driver stages the pinned R2 snapshot by default.

### Public check of the published model

The keyless command in the submission scores the published weights. It retrains nothing:

```bash
bash scripts/run_full_eval.sh --eval-file hf://datasets/Sinanxv/comicloc-scenes/eval.jsonl \
  --trained Sinanxv/comicloc-qwen3-4b-r4-champion
```

It needs public repos, or a token while they are private. The script strips tokens from its environment, so with
private repos it can only run after authorized publication.

## Seeds and determinism

| Where | Seed or setting | Status |
|---|---|---|
| Dataset builders (`build_r2`, `build_r4_grpo`, `distill_r4`) | 2026; ReST-EM injection and replay mix 2026 + 404 | Recorded (code, manifests) |
| GPT-4.1 distillation rollouts | seeds 101 and 202, temperature 0.7, top_p 0.8; replayable only from the API response cache | Recorded |
| On-policy rollouts | `r2_wc40` seeds 101–106, `r4_sft_ep1` 201–204, `r4_dpo_wc_ep2` 301–306, 713 scenes each | Recorded (in the rollout files) |
| Rollout decoding | `modal_rest_em.py` defaults: temperature 0.8, top_p 0.9, 6 turns, 1,536 new tokens | Defaults. Overrides unrecorded |
| Model each rollout tag sampled from | the tag names the model. Its exact path is unrecorded | Unrecorded |
| Training | DPO seed 42 in both runs, data_seed null. Exact SFT and ReST-EM seeds unconfirmed. | Checkpoint metadata |
| R2 GRPO | rollout temperature 1.0, 8 generations per prompt, live White Circle term | Recorded config. Not replayable |
| Soup | deterministic given its two inputs | Recorded |
| Eval | seeds 42, 43, 44; temperature 0.7, top_p 0.8, 1,536 new tokens, 8 turns | Recorded (reports) |

GPU training and vLLM sampling are not bitwise deterministic, even with fixed seeds. A retrained R4 will not match
the published weights, and its scores will move. The recorded soup scored 0.6347, 0.6294 and 0.6439 on the three
held-out seeds: mean 0.6360, std 0.0073. Its parents scored 0.6308 ± 0.0102 (iter-1) and 0.6340 ± 0.0181 (iter-2).
Those differences sit within seed noise. A rerun whose mean falls within about two recorded standard deviations is
consistent with the record. It does not prove the same weights. `compare` prints the per-seed deltas.

## Evidence and limits

The saved adapter configurations identify the R2 model as the starting point for ReST-EM and DPO iteration 1. Iteration 2 started at the epoch-2 ReST-EM merge. Both DPO training argument files record learning rate 1.5e-5, two epochs, beta 0.1 and seed 42. We read scalar fields with pickletools and verified them against the trainer state. The original R2 Hub revision was not logged, so the replay pins the snapshot examined during release preparation. The reconstructed R2 commands, original package versions and image digests remain uncertain. Restoring saved reports and replaying the preference data do not demonstrate bit-identical GPU retraining.

## Cost

Each H200 stage in `modal_rest_em.py` has a 1.5-hour timeout, so one stage costs at most 1.5 × $4.54 = $6.81 at
Modal list price. The soup is capped at $0.25 of CPU time. `launch_modal.sh` prices SFT, merge and eval with the
same guard. A full R4 retrain is SFT if needed, ReST-EM, two DPO runs, four merges, a soup and one eval. Its worst
case is about $35 on H200. Check the live balance and the `COMICLOC_MODAL_BUDGET_USD` guard first. The rollouts and
the dataset rebuilds are not needed when you train from the frozen datasets.

## Independent checks

See [the H200 rerun and local MLX benchmark](EXPERIMENTS.md). The R4 Hub revision after the model card update is `f1160a7229f714575a26f80653ba9981d7cccfaa`. All other files match the original revision `38d4c467cc9c7b90fa83f996e54f9d46747da207`.
