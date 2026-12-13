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
- modal
pretty_name: ComicLoc SFT v4 (GPT-4.1 Best-of-N distilled)
---

# Sinanxv/comicloc-sft-v4

Round 4 supervised warmup set for ComicLoc-Agent: multi-turn tool-use trajectories that end in strict JSON
translations. Source: `data/built-r4/distill_manifest.json` (Hub commit `557561770f30`).

- **Rows:** 1,103 train, 127 validation.
- **Train rows by source:** 162 GPT-4.1 Best-of-N trajectories that passed the gate, 360 gold fallback, 320 R3
  synthetic, 129 injection-hardening rows, plus replay (11.97% replay share).
- **Teacher:** OpenAI `gpt-4.1`, 946 rollouts over 473 Pepper&Carrot train scenes (seeds 101, 202), USD 18.49 total.
- **Gate:** at most 5 turns, at least 1 tool call, composite 0.72 or higher, bubble coverage 0.95 or higher, bubble fit
  0.85 or higher, glossary 0.90 or higher, plus valid JSON, zero residual script and no tool errors. 153 of 946
  rollouts passed.
- **Result:** `r4_sft_ep1` scored held-out 0.5418 ± 0.0167, fresh 0.8512 ± 0.0076 (the best fresh score of any 4B
  ComicLoc checkpoint) and general capability 0.9861 (`eval_results_r4/r4_sft_ep1/`). Held-out fell below the R2
  champion (0.6276).

## License and disclosure

- Pepper&Carrot-derived rows: [Pepper&Carrot](https://www.peppercarrot.com) by David Revoy and contributors,
  **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/), adapted: text was extracted, translated and
  re-lettered. Attribution: "Pepper&Carrot, David Revoy, CC BY 4.0, www.peppercarrot.com".
- Synthetic KR/CN/JA episodes and model-generated trajectories: Apache-2.0.
- Built for the White Circle Halo Competition (track `ft-hf`) with Halo 1.3.0 on one Modal H200. Private on the Hub
  until the final submission.
- Contamination check against the held-out `eval.jsonl` (`f3249dc8`) and fresh `fresh_eval.jsonl` (`53b4ab08`): 0 leaks.
