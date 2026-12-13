# ComicLoc-Agent datasets

Dataset cards for the Hugging Face datasets behind the Halo Competition submission (track `ft-hf`,
model `Qwen/Qwen3-4B-Instruct-2507`, judged checkpoint `Sinanxv/comicloc-qwen3-4b-r4-champion`).
All repos are private on the Hub until the final submission. Cards for the Round 4 datasets also
live under `competition_draft/model_cards/datasets/` for the Hub upload; this directory is the
complete set for the ported repository.

| Card | Hub dataset | Round | Role |
|---|---|---|---|
| [comicloc-scenes.md](comicloc-scenes.md) | `Sinanxv/comicloc-scenes` | all | canonical scene splits: `train.jsonl`, `val.jsonl`, `eval.jsonl` (held-out), `fresh_eval.jsonl` |
| [comicloc-sft-v2.md](comicloc-sft-v2.md) | `Sinanxv/comicloc-sft-v2` | 2 | LoRA SFT warmup rows |
| [comicloc-grpo-v2.md](comicloc-grpo-v2.md) | `Sinanxv/comicloc-grpo-v2` | 2 | environmental GRPO prompts |
| [comicloc-sft-v3.md](comicloc-sft-v3.md) | `Sinanxv/comicloc-sft-v3` | 3 | SFT scaling-ablation rows |
| [comicloc-grpo-v3.md](comicloc-grpo-v3.md) | `Sinanxv/comicloc-grpo-v3` | 3 | GRPO scaling-ablation prompts |
| [comicloc-sft-v4.md](comicloc-sft-v4.md) | `Sinanxv/comicloc-sft-v4` | 4 | GPT-4.1 Best-of-N distilled SFT |
| [comicloc-rest-em-v4-det.md](comicloc-rest-em-v4-det.md) | `Sinanxv/comicloc-rest-em-v4-det` | 4 | ReST-EM, deterministic gate (ablation) |
| [comicloc-rest-em-v4-wc.md](comicloc-rest-em-v4-wc.md) | `Sinanxv/comicloc-rest-em-v4-wc` | 4 | ReST-EM + live White Circle filter |
| [comicloc-dpo-v4-wc.md](comicloc-dpo-v4-wc.md) | `Sinanxv/comicloc-dpo-v4-wc` | 4 | DPO iter-1 preference pairs |
| [comicloc-dpo-v4-iter2-wc.md](comicloc-dpo-v4-iter2-wc.md) | `Sinanxv/comicloc-dpo-v4-iter2-wc` | 4 | SFX + WC DPO iter-2 pairs |
| [comicloc-dpo-v5-sonnet-sfx-wc.md](comicloc-dpo-v5-sonnet-sfx-wc.md) | `Sinanxv/comicloc-dpo-v5-sonnet-sfx-wc` | 5 | Sonnet-teacher + SFX DPO pairs (follow-up) |
| [comicloc-dpo-v6-tightfit-wc.md](comicloc-dpo-v6-tightfit-wc.md) | `Sinanxv/comicloc-dpo-v6-tightfit-wc` | 6 | bubble-fit tightfit DPO pairs (follow-up) |

Every Pepper&Carrot-derived row is an adaptation of [Pepper&Carrot](https://www.peppercarrot.com) by
David Revoy and contributors, **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/):
"Pepper&Carrot, David Revoy, CC BY 4.0, www.peppercarrot.com". Synthetic episodes and model-generated
trajectories are Apache-2.0. Built for the White Circle Halo Competition.
