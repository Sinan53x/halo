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
- dpo
- halo
- modal
pretty_name: ComicLoc DPO v4 (White Circle preference pairs, iter-1)
---

# Sinanxv/comicloc-dpo-v4-wc

Round 4 on-policy multi-turn preference pairs for DPO iter-1 (`configs/dpo_qwen3_4b_wc_r4.yaml`). Source:
`data/built-r4/dpo_wc_r4_manifest.json` (Hub commit `73f67fc5f563`).

- **Pairs:** 456 in total (413 train, 43 test) over 315 scenes.
- **Pair types:** 188 worst-score margin, 178 JSON or adequacy failure, 64 White Circle policy, 26 mid-score margin.
- **Mean score:** chosen 0.7881, rejected 0.2763.
- **Chosen** trajectories are valid JSON, have zero residual script and zero tool errors, use 5 turns or fewer, and pass
  White Circle v2. **Rejected** ones are flagged by White Circle v2 or score at least 0.15 lower.
- **Result:** `r4_dpo_wc_ep2`, trained from the R2 champion, scored held-out 0.6308 ± 0.0102, fresh 0.8420 ± 0.0020 and
  general capability 1.0000. It is one parent of the judged soup `Sinanxv/comicloc-qwen3-4b-r4-champion`
  (0.6360 ± 0.0073).

## License and disclosure

- Pepper&Carrot-derived rows: [Pepper&Carrot](https://www.peppercarrot.com) by David Revoy and contributors,
  **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/), adapted: text was extracted, translated and
  re-lettered. Attribution: "Pepper&Carrot, David Revoy, CC BY 4.0, www.peppercarrot.com".
- Synthetic KR/CN/JA episodes and model-generated trajectories: Apache-2.0.
- Built for the White Circle Halo Competition (track `ft-hf`) with Halo 1.3.0 on one Modal H200. Private on the Hub
  until the final submission.
- Contamination check against the held-out `eval.jsonl` (`f3249dc8`) and fresh `fresh_eval.jsonl` (`53b4ab08`): 0 leaks.
