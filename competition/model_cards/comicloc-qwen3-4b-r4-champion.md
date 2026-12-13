---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
datasets:
  - Sinanxv/comicloc-scenes
  - Sinanxv/comicloc-sft-v4
  - Sinanxv/comicloc-rest-em-v4-det
  - Sinanxv/comicloc-rest-em-v4-wc
  - Sinanxv/comicloc-dpo-v4-wc
  - Sinanxv/comicloc-dpo-v4-iter2-wc
tags:
  - comic-localization
  - tool-use
  - dpo
  - rest-em
  - model-soup
  - halo
  - modal
  - korean
  - chinese
  - japanese
  - english
---

# ComicLoc Qwen3-4B R4 Champion (White Circle DPO iter-1 + iter-2 weight soup)

**Built for the White Circle Halo Competition** (track `ft-hf`, best-use tracks modal, openrouter, firecrawl,
white-circle). This is the judged checkpoint.

ComicLoc-Agent post-trains `Qwen/Qwen3-4B-Instruct-2507` into a tool-using Korean, Chinese and Japanese to English
comic localization agent. Given one page's speech bubbles and sound effects, the model calls four deterministic
tools (glossary lookup/update, bubble-fit check, continuity check) over up to 8 turns. It returns strict JSON with
one English translation per bubble id, inside each bubble's character budget.

This repo holds `comicloc-r4-soup-dpo-i1-i2`, a 50/50 bf16 weight average of two on-policy White Circle DPO
checkpoints: `r4_dpo_wc_ep2` and `r4_dpo_iter2_from_restem_ep1`. All of Round 4 was trained, merged and evaluated on
one Modal H200, with `halo:hopper-1.3.0` for training and `halo:vllm-0.32.0-1.3.0` for the keyless eval.

## Training recipe (Round 4, Modal 1x H200)

The starting point is the Round 2 champion [Sinanxv/comicloc-qwen3-4b](https://huggingface.co/Sinanxv/comicloc-qwen3-4b)
(LoRA SFT + Halo environmental GRPO with a White Circle trajectory term, held-out 0.6276).

1. **Distilled SFT** on [comicloc-sft-v4](https://huggingface.co/datasets/Sinanxv/comicloc-sft-v4): 1,103 train rows.
   162 are GPT-4.1 Best-of-N trajectories that passed a strict gate; the rest are gold, R3 synthetic, injection and
   replay rows. OpenAI spend was USD 18.49. Checkpoint `r4_sft_ep1`.
2. **On-policy ReST-EM** from pooled R2 and R4 rollouts (7,130 loaded), with a deterministic gate. There are two
   arms. The deterministic-only arm,
   [comicloc-rest-em-v4-det](https://huggingface.co/datasets/Sinanxv/comicloc-rest-em-v4-det) with 1,025 rows, is the
   ablation. The other arm adds the live White Circle v2 policy `8172f538` as a filter:
   [comicloc-rest-em-v4-wc](https://huggingface.co/datasets/Sinanxv/comicloc-rest-em-v4-wc), 1,022 rows. The filter
   checked 425 candidates with 1,275 events and 0 retries, and rejected 65 (15.3%).
3. **On-policy WC-DPO iter-1** (`configs/dpo_qwen3_4b_wc_r4.yaml`, TRL's `DPOTrainer` inside the Halo 1.3.0 image
   via `scripts/modal_rest_em.py`, LoRA-64, beta 0.1, lr 1.5e-5, 2 epochs) from the R2 champion on
   [comicloc-dpo-v4-wc](https://huggingface.co/datasets/Sinanxv/comicloc-dpo-v4-wc): 456 multi-turn pairs.
   Chosen trajectories are White Circle PASS, valid JSON, have zero tool errors and use 5 turns or fewer. Rejected
   ones are White Circle FLAGGED or score at least 0.15 lower.
4. **SFX + WC DPO iter-2**, checkpoint 83 from a two-epoch run initialized at WC ReST-EM checkpoint 74 on
   [comicloc-dpo-v4-iter2-wc](https://huggingface.co/datasets/Sinanxv/comicloc-dpo-v4-iter2-wc): 746 pairs, 229 of
   them targeting SFX coverage gaps.
5. **Weight soup**: `modal run scripts/modal_rest_em.py --stage soup --alpha 0.5` over the merged iter-1 and
   iter-2 checkpoints.

## Measured results (3 seeds: 42, 43, 44; temperature 0.7, top_p 0.8, max 8 turns)

All numbers are `aggregate` values from the keyless reports in `eval_results_r4/` (R4) and `eval_results_r2/` (R2).

| Checkpoint | Held-out 135 (`f3249dc8`) | Fresh 25 (`53b4ab08`) | General cap. 24 |
|---|---|---|---|
| Qwen3-4B-Instruct-2507 (base) | 0.2047 ± 0.0060 | 0.6455 | 0.9861 |
| R2 WC-GRPO step 40 (previous champion) | 0.6276 ± 0.0069 | 0.8411 | 1.0000 |
| R4 distilled SFT ep1 | 0.5418 ± 0.0167 | **0.8512** ± 0.0076 | 0.9861 |
| R4 ReST-EM, deterministic gate ep2 (ablation) | 0.6152 ± 0.0079 | 0.8486 ± 0.0054 | 1.0000 |
| R4 ReST-EM + White Circle filter ep2 | 0.6246 ± 0.0007 | 0.8428 ± 0.0053 | 1.0000 |
| R4 WC-DPO iter-1 ep2 | 0.6308 ± 0.0102 | 0.8420 ± 0.0020 | 1.0000 |
| R4 SFX+WC DPO iter-2 ep1 | 0.6340 ± 0.0181 | 0.8307 ± 0.0066 | 0.9861 |
| **R4 soup (this model)** | **0.6360 ± 0.0073** | 0.8405 ± 0.0130 | **1.0000** ± 0.0000 |
| GPT-4.1 (seed 42 only, keyed diagnostic) | 0.6328 | 0.9014 | - |

This model scores 0.6347, 0.6294 and 0.6439 on held-out seeds 42, 43 and 44. That is +0.4313 over base (3.11x) and
+0.0084 over the R2 champion (0.6276). The GPT-4.1 reference uses one seed. The gap is within one seed standard
deviation. A second H200 run with the staged weights reproduced 0.6391 (base 0.2034) on the same 135 scenes; on a
separately frozen 100-scene set it scored 0.8458 (base 0.7380) and passed 75/75 instruction-injection trials
(base 51/75).

**Follow-up rounds (measured, not this model).** Round 5 trained LoRA and full RPO arms on a Claude Sonnet 5.5
teacher DPO set (`Sinanxv/comicloc-dpo-v5-sonnet-sfx-wc`, 1,173 pairs); the best R5 arm scored 0.6335 held-out.
Round 6 trained bubble-fit 'tightfit' DPO (`Sinanxv/comicloc-dpo-v6-tightfit-wc`, 558 pairs) and blended it; the
best blend reached 0.6375 held-out and 193/405 on the strict all-lines-fit check (vs 166/405 here), but a paired
bootstrap put the gain at +0.00153 (approx. 95% CI -0.00674..+0.00960), within noise. This model stays the judged
checkpoint. Reports: `eval_results_r5/`, `eval_results_r6/`.

| Held-out sub-metric (3-seed mean) | This model | GPT-4.1 (seed 42) |
|---|---|---|
| Valid JSON | **87.41%** | 83.70% |
| Bubble coverage | **78.01%** | 73.13% |
| SFX coverage | 21.96% | **27.28%** |
| Glossary consistency | 61.72% | **64.15%** |
| Bubble fit | 64.56% | **67.27%** |
| chrF++ | 33.66 | **35.96** |
| Tool-error rate | **0.11%** | 0.14% |
| Answered | **100.0%** | 94.8% |
| Tool calls per scene | **9.17** | 10.62 |

On fresh scenes, this model scores SFX 41.0%, chrF++ 59.85 and a 0.00% tool-error rate.

## Diagnostic side studies (keyed; not the official keyless metric)

**Live White Circle v2 audit** (`data/wc_audit_report_r4.json`): 60 held-out scenes (20 KO / 20 ZH / 20 JA, seed 42)
x 5 arms, 300 checks, 900 events at 2.994 events/s, 0 retries, 100% verdict coverage.

| Arm | Pass rate | KO / ZH / JA flag rate |
|---|---|---|
| R2 WC-GRPO step 40 | 75.0% | 30% / 10% / 35% |
| R4 WC ReST-EM | **88.3%** | 10% / 10% / 15% |
| R4 WC-DPO iter-2 | 83.3% | 15% / 25% / 10% |
| R4 WC-DPO iter-1 | 80.0% | 15% / 15% / 30% |
| **R4 soup (this model)** | 78.3% | 30% / 20% / 15% |

**Matched frontier ceiling** (`data/frontier_ceiling_summary.json`, the same 60 held-out + 25 fresh scenes, seed 42).
This model's rows are rescored from its saved seed-42 answers with the frozen `score_scene` / `aggregate_run`.

| Model | Held-out 60 | Fresh 25 |
|---|---|---|
| Claude Sonnet 5.5 (OpenRouter) | 0.6719 | 0.9175 |
| GPT-4.1 | 0.6375 | 0.9014 |
| **ComicLoc 4B R4 soup (this model)** | 0.6231 | 0.8453 |
| ComicLoc 4B R2 champion | 0.6186 | 0.8380 |
| Gemini 4 Hydrogen (OpenRouter) | 0.5607 | 0.9137 |
| Base Qwen3-4B | 0.2032 | 0.6143 |

## Reproduce (keyless, one command)

```bash
bash scripts/run_full_eval.sh \
  --eval-file hf://datasets/Sinanxv/comicloc-scenes/eval.jsonl \
  --trained Sinanxv/comicloc-qwen3-4b-r4-champion
```

## Limitations

- Korean, Chinese and Japanese to English only, on Pepper&Carrot-style and synthetic manhwa pages, not scanned
  commercial comics. Text extraction and re-lettering are frozen.
- The GPT-4.1 comparison uses one seed. On the matched 60-scene ceiling, GPT-4.1 and Claude Sonnet 5.5 lead this
  model.
- On the fresh split this model trails R4 SFT, the deterministic ReST-EM ablation and the R2 champion.
- Its White Circle pass rate (78.3%) is below its WC ReST-EM and DPO ancestors.
- SFX is the weakest sub-metric.
- A Qwen/Qwen3-8B probe on `comicloc-rest-em-v4-wc` scored 0.000 valid JSON and 0.4583 general capability. Qwen3-8B
  emits `<think>` blocks by default, and the frozen harness requires bare JSON.

## License and disclosure

- Weights: **Apache-2.0**, the same as the Qwen3 base.
- Comic pages come from [Pepper&Carrot](https://www.peppercarrot.com) by David Revoy and contributors, **CC BY 4.0**
  (https://creativecommons.org/licenses/by/4.0/), adapted: text was extracted, translated and re-lettered.
  Attribution: "Pepper&Carrot, David Revoy, CC BY 4.0, www.peppercarrot.com".
- Synthetic episodes are Apache-2.0, generated with OpenAI gpt-4.1-mini and gpt-4.1.
- Built for the White Circle Halo Competition with Halo 1.3.0 on Modal. The GPT-4.1 reference, the White Circle audits
  and the frontier ceiling are keyed diagnostics. The reported composite scores come from the keyless
  `scripts/run_full_eval.sh` harness.
