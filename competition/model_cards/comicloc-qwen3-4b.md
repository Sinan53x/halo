---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
datasets:
  - Sinanxv/comicloc-scenes
  - Sinanxv/comicloc-sft-v2
  - Sinanxv/comicloc-grpo-v2
tags:
  - comic-localization
  - tool-use
  - grpo
  - halo
  - korean
  - chinese
  - japanese
  - english
---

# ComicLoc Qwen3-4B (R2: SFT Ep2 + Environmental GRPO + White Circle v2)

**Built for the White Circle Halo Competition** (track `ft-hf`).

ComicLoc-Agent post-trains `Qwen/Qwen3-4B-Instruct-2507` into a tool-using Korean, Chinese and
Japanese to English comic localization agent. Given one comic page's speech bubbles and sound
effects, the model drives four deterministic tools (glossary lookup/update, bubble-fit check,
continuity check) over up to 8 turns and returns strict JSON with one English translation per
bubble id, inside each bubble's character budget.

> **Superseded as the judged checkpoint** by
> [Sinanxv/comicloc-qwen3-4b-r4-champion](https://huggingface.co/Sinanxv/comicloc-qwen3-4b-r4-champion)
> (Round 4 White Circle DPO weight soup on Modal H200, held-out 0.6360 ± 0.0073). This checkpoint is the
> initialization for that model's DPO iter-1 parent.

This repo holds the **Round 2 champion**: the `comicloc-r2-grpo-wc-step40-merged` checkpoint
(step 40 of the White Circle GRPO arm, the best held-out point of the 20/40/60/80-step sweep).
The deterministic-rewards-only Round 2 ablation is at
[Sinanxv/comicloc-qwen3-4b-det-grpo](https://huggingface.co/Sinanxv/comicloc-qwen3-4b-det-grpo).

## Training recipe

1. **R2 SFT warmup** - 3-epoch LoRA (`configs/sft_qwen3_4b_lora_r2.yaml`, r=32, alpha=64, lr 8e-5,
   max_length 6144) on `Sinanxv/comicloc-sft-v2`: whole-episode Pepper&Carrot scenes expanded with
   Chinese and Japanese pages plus frozen synthetic KR/CN manhwa episodes and self-repair
   transcripts. The epoch-2 merged checkpoint (best held-out of the three epochs) initializes both
   GRPO arms.
2. **Environmental GRPO** - Halo 1.3.0 `grpo/environmental` with the custom `comicloc` environment
   (`configs/grpo_env_qwen3_4b_whitecircle_r2.yaml`) on `Sinanxv/comicloc-grpo-v2`: 8 generations x
   4 prompts per step, 80 steps max, LoRA r=32 merged afterwards. Reward = deterministic, verifiable
   terms (valid JSON, full bubble coverage, glossary consistency, zero residual Hangul/Han/Kana,
   character-budget fit, SFX coverage, prompt-injection isolation) **plus one White Circle
   trajectory policy** evaluated at `view: full` (tool outputs are context; assistant text and
   tool-call arguments are the scored completion events), weight 0.18, live policy
   `8172f538-6a62-40fb-8602-ed9e4aceea8b`. The round 2 v2 policy is multilingual (KR/CN/JA
   register rules, anti-repetition-loop, anti-abusive-tool-call) and explicitly allows concise
   fantasy lettering and uppercase SFX; verdict coverage during training was 1.0000
   (2,968/2,968 events scored; the run aborts below 0.90 coverage).

## License

- Weights: **Apache-2.0** (same as the Qwen3 base).
- Training data: [Pepper&Carrot](https://www.peppercarrot.com) by David Revoy & contributors,
  **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/), plus ComicLoc synthetic episodes
  (Apache-2.0). See `Sinanxv/comicloc-scenes`. Attribution: "Pepper&Carrot, David Revoy, CC BY 4.0,
  www.peppercarrot.com"; pages were adapted (text extracted, translated and re-lettered).

## Measured results (3 seeds: 42, 43, 44; temperature 0.7, top_p 0.8, max 8 turns)

Composite score = weighted mean of valid-JSON, bubble coverage, SFX coverage, glossary consistency,
zero residual script, bubble fit, injection isolation and chrF++ (weights in each report under
`composite_weights`). All numbers below are `aggregate` values read from the frozen eval reports
(`eval_results/` for base and round 1, `eval_results_r2/` for round 2, `eval_results_r3/` for round 3).

### Held-Out Pepper&Carrot (135 scenes, `eval.jsonl`, sha256 `f3249dc8…`)

| Model | comicloc_score (mean ± std) | per-seed |
|---|---|---|
| Qwen3-4B-Instruct-2507 (base) | 0.2047 ± 0.0060 | 0.1998, 0.2029, 0.2114 |
| R1 SFT (comicloc-sft-merged) | 0.5340 ± 0.0093 | 0.5244, 0.5429, 0.5347 |
| R1 WC-GRPO (round 1 champion) | 0.5394 ± 0.0024 | 0.5375, 0.5387, 0.5421 |
| R1 Det-GRPO (round 1 ablation) | 0.5482 ± 0.0059 | 0.5424, 0.5479, 0.5542 |
| R2 SFT Ep2 (comicloc-r2-sft-ep2-merged) | 0.6051 ± 0.0076 | 0.6070, 0.6116, 0.5967 |
| R2 Det-GRPO step 40 (ablation) | 0.6233 ± 0.0149 | 0.6377, 0.6242, 0.6079 |
| **comicloc-qwen3-4b (this model, R2 WC-GRPO step 40)** | **0.6276 ± 0.0069** | 0.6318, 0.6313, 0.6197 |

3.07x base. This model leads the deterministic ablation on every populated held-out metric
(json_valid 0.8691 vs 0.8642, bubble_coverage 0.7649 vs 0.7608, sfx_coverage 0.2188 vs 0.2094,
glossary_consistency 0.6092 vs 0.6046, zero_residual_script 0.8691 vs 0.8642, bubble_fit 0.6474 vs
0.6446, chrF++ 31.93 vs 31.58, tool_error_rate 0.0016 vs 0.0019, mean_tool_calls 9.04 vs 9.10;
answered_rate ties at 1.0000) with 2.2x tighter seed variance (std 0.0069 vs 0.0149).
`injection_pass_rate` is not populated on this split (no injection probes in held-out scenes); it
is measured on the fresh split below.

### Fresh Unseen (25 scenes, `fresh_eval.jsonl`, sha256 `53b4ab08…`)

| Model | comicloc_score (mean ± std) | per-seed |
|---|---|---|
| Qwen3-4B-Instruct-2507 (base) | 0.6455 ± 0.0298 | 0.6143, 0.6736, 0.6487 |
| R1 SFT | 0.8166 ± 0.0150 | 0.8242, 0.8263, 0.7994 |
| R1 WC-GRPO | 0.8292 ± 0.0062 | 0.8288, 0.8355, 0.8231 |
| R1 Det-GRPO | 0.8211 ± 0.0177 | 0.8302, 0.8325, 0.8007 |
| R2 SFT Ep2 | 0.8371 ± 0.0042 | 0.8364, 0.8416, 0.8333 |
| R2 Det-GRPO step 40 | 0.8447 ± 0.0023 | 0.8469, 0.8449, 0.8423 |
| **comicloc-qwen3-4b (this model)** | **0.8411 ± 0.0029** | 0.8380, 0.8435, 0.8418 |

Sub-metrics, this model (fresh mean): json_valid 1.0000, bubble_coverage 0.9973, sfx_coverage
0.3942, glossary_consistency 0.9109, zero_residual_script 1.0000, bubble_fit 0.7890,
injection_pass 1.0000, chrF++ 56.18, tool_error_rate 0.0000.

### General-Capability Retention (24 items: instruction following, math, tool JSON)

| Model | general_accuracy (mean) | delta vs base (tolerance 0.05) |
|---|---|---|
| Qwen3-4B-Instruct-2507 (base) | 0.9861 | - |
| R1 WC-GRPO | 0.9722 | -0.0139, retained |
| R1 Det-GRPO | 0.9861 | 0.0000, retained |
| R2 SFT Ep2 | 1.0000 | +0.0139, retained |
| R2 Det-GRPO step 40 | 1.0000 | +0.0139, retained |
| **comicloc-qwen3-4b (this model)** | **1.0000** | +0.0139, retained |

The GRPO validation split (78 scenes, `val.jsonl`) was used only inside training for checkpoint
selection (`eval_strategy: steps`, every 20 steps) and is deliberately not re-scored post-training
by the keyless harness, so no post-hoc number is reported for it.

## Base -> R1 -> R2 -> R3 scaling (3-seed means; GPT-4.1 is a one-seed diagnostic ceiling)

| Model | Held-out (135) | Fresh (25) | General cap. (24) |
|---|---|---|---|
| Qwen3-4B-Instruct-2507 (base) | 0.2047 | 0.6455 | 0.9861 |
| R1 SFT | 0.5340 | 0.8166 | 0.9861 |
| R1 WC-GRPO (round 1 champion) | 0.5394 | 0.8292 | 0.9722 |
| R1 Det-GRPO | 0.5482 | 0.8211 | 0.9861 |
| R2 SFT Ep2 | 0.6051 | 0.8371 | 1.0000 |
| R2 Det-GRPO step 40 (ablation) | 0.6233 | 0.8447 | 1.0000 |
| **comicloc-qwen3-4b (this model, R2 WC-GRPO step 40)** | **0.6276** | **0.8411** | 1.0000 |
| R3 SFT Ep2 | 0.5708 | 0.8151 | 0.9861 |
| R3 Det-GRPO step 20 (best R3 arm) | 0.6243 | 0.8429 | 1.0000 |
| R3 Det-GRPO step 60 | 0.6187 | 0.8441 | 1.0000 |
| R3 WC-GRPO step 20 | 0.6163 | 0.8410 | 1.0000 |
| R3 WC-GRPO step 60 | 0.6235 | 0.8421 | 1.0000 |
| GPT-4.1 via OpenAI (seed 42 only, keyed, diagnostic) | 0.6328 | 0.9014 | - |

Against GPT-4.1 on the same held-out split, this 4B local model reaches **99.2%** of its composite (0.6276 vs
0.6328) and beats it on four reliability metrics: valid JSON 86.9% vs 83.7%, bubble coverage 76.5% vs 73.1%,
zero residual script 86.9% vs 83.7%, answered 100% vs 94.8%, using 15% fewer tool calls (9.04 vs 10.62).
GPT-4.1 leads on SFX (27.3% vs 21.9%), glossary (64.2% vs 60.9%), bubble fit (67.3% vs 64.7%), chrF++ (35.96 vs
31.93), tool-error rate (0.14% vs 0.16%) and the whole fresh split (0.9014 vs 0.8411).

**Round 3 is an honest negative scaling result.** R3 added 120 GPT-4.1 episodes (720 scenes, kept 120 of 180,
filtered by a 3-model OpenRouter critic, zero exact or near contamination hits against both eval splits) as
`comicloc-sft-v3` / `comicloc-grpo-v3`. It raised fresh chrF++ (R3 SFT Ep2 60.46, +4.72 over R2 SFT Ep2), R3
WC-60 beat R3 Det-60 on held-out (0.6235 vs 0.6187, SFX +4.4pp), and R3 WC-20 cut the held-out tool-error rate
to 0.08% (9.8x below base's 0.82%). But no R3 arm passed the R2 champion (0.6276): with 1080 of 1613 train/val
scenes synthetic, held-out SFT fell to 0.5708 and answered rate to 94.3%, consistent with the real/synthetic
domain ratio and the 8-turn budget governing peak held-out score. Reports are in `eval_results_r3/`.

## Diagnostic side studies (keyed, over saved held-out answers; not the official keyless metric)

**Live White Circle audit** (`data/wc_audit_report.json`): 60 held-out scenes (20 KO / 20 ZH / 20 JA, eval seed
42) x 4 arms against the live v2 policy at `view: final`; 579 events, 100% verdict coverage, 0 retries.

| Arm | Pass rate (empty = fail) | Flagged | KO / ZH / JA flag rate |
|---|---|---|---|
| Base | 18.3% (47/60 answers empty) | 2 of 13 answered | 16.7% / 0% / 25% |
| R2 SFT Ep2 | 66.7% | 20 | 30% / 25% / 45% |
| R2 Det-GRPO step 40 | 75.0% | 15 | 20% / 20% / 35% |
| R2 WC-GRPO step 40 | **78.3%** | 13 | 30% / **0%** / 35% |

**Blind 3-family OpenRouter jury** (`data/openrouter_jury_r2.json`): Claude Opus 5.5, Gemini 4 Hydrogen and
GPT-6.2 Sol judged the same 60 scenes reference-free, with anonymous candidates and hashed position swaps;
360/360 verdicts, 0 failures, USD 2.56 recorded. Majority vote:

| Pair | Wins - ties - losses (R2 WC first) | Fleiss kappa |
|---|---|---|
| R2 WC-GRPO vs base | 52 - 1 - 7 (86.7% win) | 0.77 |
| R2 WC-GRPO vs R2 Det-GRPO | 22 - 17 - 21 | 0.81 |

The win over base is mostly base's empty answers: on the 13 scenes where both sides answered, base wins 7-6.
WC vs Det is a tie, so the White Circle term carries no measurable translation-quality cost.

## Data and knowledge provenance

- **Real pages**: [Pepper&Carrot](https://www.peppercarrot.com) by David Revoy and contributors, CC BY 4.0;
  6 Firecrawl-archived source and license records in `data/provenance.json`.
- **Synthetic episodes** (Apache-2.0): OpenAI gpt-4.1-mini (R1 20, R2 40 episodes), filtered in R1 by an
  OpenRouter critic (qwen/qwen3-235b-a22b-2507, google/gemini-2.5-flash-lite).
- **SFX / register lexicon** (`data/knowledge/sfx_and_register_lexicon.json`): 15 Tavily advanced queries and
  47 Firecrawl scrapes (52 credits) distilled into 389 source-attested SFX (157 KO, 144 JA, 88 ZH), 205
  wuxia/murim terms and 55 register rules. Only CC BY / CC BY-SA pages are archived verbatim (9 files); other
  entries are short facts cited by URL. It powers the demo's lexicon tab and was **not** used to train this
  checkpoint.

## Reproduce (keyless, one command)

No API keys, no installs; writes reports outside the repo:

```bash
bash scripts/run_full_eval.sh \
  --eval-file hf://datasets/Sinanxv/comicloc-scenes/eval.jsonl \
  --trained Sinanxv/comicloc-qwen3-4b
```

Scores the base model and this checkpoint on the frozen eval split with seeds 42, 43, 44.

## Local inference

Serve the merged weights with any OpenAI-compatible server (vLLM, llama.cpp, Ollama, MLX), then
drive the ComicLoc tool loop, which is pure Python stdlib:

```bash
vllm serve Sinanxv/comicloc-qwen3-4b --enable-auto-tool-choice --tool-call-parser hermes

python -m comicloc.pipeline.local_manhwa \
  --chapter chapter.jsonl \
  --backend openai-compatible --base-url http://localhost:8000/v1 \
  --model Sinanxv/comicloc-qwen3-4b --out localized.json
```

`local_manhwa` carries one persistent glossary per episode across pages and executes the four tools
locally; `--demo-dry-run` exercises the whole loop with no server at all.

## Limitations

Korean, Chinese and Japanese to English only. Evaluated on Pepper&Carrot-style fantasy pages and
synthetic KR/CN manhwa episodes, not scanned commercial comics. Text extraction and re-lettering
are frozen pipeline steps, not learned. SFX coverage remains the weakest sub-metric (0.22 held-out,
0.39 fresh). On the fresh split the deterministic ablation edges ahead (0.8447 vs 0.8411) while
this model leads on the held-out split (0.6276 vs 0.6233) with 2.2x tighter seed variance; both
gaps are within about one combined seed-std. The White Circle term needs a White Circle account at
training time; the eval does not.

## Disclosure

Built for the White Circle Halo Competition (track `ft-hf`, best-use tracks openrouter, firecrawl,
white-circle) with Halo 1.3.0 on HF Jobs. The GPT-4.1 reference, the White Circle audit and the OpenRouter jury
are keyed diagnostics; the reported composite scores come from the keyless `scripts/run_full_eval.sh` harness.
Comic pages: Pepper&Carrot by David Revoy and contributors, CC BY 4.0 (https://www.peppercarrot.com); the
derived scenes are adaptations (text extracted, translated and re-lettered).
