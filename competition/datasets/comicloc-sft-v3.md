---
license: cc-by-4.0
language:
- en
- ja
- ko
- zh
task_categories:
- translation
- text-generation
tags:
- comics
- localization
- tool-use
- sft
- halo
pretty_name: ComicLoc SFT v3 (R3 scaling ablation)
---

# Sinanxv/comicloc-sft-v3

Round 3 SFT set for the data-scaling ablation: it adds 120 GPT-4.1 synthetic episodes (720 scenes,
kept 120 of 180 candidates after a three-model OpenRouter critic filter) on top of the R2 mix.
Source: `data/built-r3/build_manifest.json` (seed 2026).

- **Scene pool:** 1,439 train and 174 validation scenes; train/val by language KO 563 / ZH 546 /
  JA 504 and by source 1,080 OpenAI synthetic + 533 Pepper&Carrot.
- **Rows:** 1,425 comicloc rows including 495 bubble-fit repair rows (34.7% of scenes), 361
  continuity-repair rows, 224 adversarial injection rows (12.0%) and 225 replay rows; at most 6
  assistant turns and 8 calls per turn.
- **Critic filter:** episodes judged by `qwen/qwen3-235b-a22b-2507`, `google/gemini-3.8-flash` and
  `deepseek/deepseek-chat-v3` on OpenRouter; zero exact or near contamination hits against both eval
  splits.
- **Result:** an honest negative scaling result. `r3_sft_ep2` scored held-out 0.5708, below every R2
  arm; no R3 arm passed the R2 champion (0.6276). R3 synthetic scenes were later reused as gold
  fallback rows in R4 ReST-EM. Reports in `eval_results_r3/`.

## License and disclosure

- Pepper&Carrot-derived rows: [Pepper&Carrot](https://www.peppercarrot.com) by David Revoy and
  contributors, **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/), adapted: text was
  extracted, translated and re-lettered. Attribution: "Pepper&Carrot, David Revoy, CC BY 4.0,
  www.peppercarrot.com".
- Synthetic episodes (OpenAI `gpt-4.1`): Apache-2.0.
- Built for the White Circle Halo Competition (track `ft-hf`) with Halo 1.3.0 on HF Jobs. Private on
  the Hub until the final submission.
- Contamination check against the held-out `eval.jsonl` (`f3249dc8`) and fresh `fresh_eval.jsonl`
  (`53b4ab08`): clean.
