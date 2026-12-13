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
pretty_name: ComicLoc DPO v4 iter-2 (SFX + White Circle pairs)
---

# Sinanxv/comicloc-dpo-v4-iter2-wc

Round 4 DPO iter-2 pairs, built on-policy from the White Circle ReST-EM checkpoint. This set adds pairs that target
SFX coverage gaps. Source: `data/built-r4/dpo_wc_iter2_r4_manifest.json` (Hub commit `ff04d6ec8e1e`).

- **Pairs:** 746 in total (660 train, 86 test) over 474 scenes.
- **Pair types:** 229 SFX-coverage gap, 204 worst-score margin, 204 JSON or adequacy failure, 65 White Circle policy,
  44 mid-score margin.
- **Mean score:** chosen 0.7905, rejected 0.3829.
- **Result:** `r4_dpo_iter2_from_restem_ep1` scored held-out 0.6340 ± 0.0181 (above GPT-4.1's seed-42 0.6328), fresh
  0.8307 ± 0.0066 (chrF++ 60.86) and general capability 0.9861. It is the other parent of the judged soup.

## License and disclosure

- Pepper&Carrot-derived rows: [Pepper&Carrot](https://www.peppercarrot.com) by David Revoy and contributors,
  **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/), adapted: text was extracted, translated and
  re-lettered. Attribution: "Pepper&Carrot, David Revoy, CC BY 4.0, www.peppercarrot.com".
- Synthetic KR/CN/JA episodes and model-generated trajectories: Apache-2.0.
- Built for the White Circle Halo Competition (track `ft-hf`) with Halo 1.3.0 on one Modal H200. Private on the Hub
  until the final submission.
- Contamination check against the held-out `eval.jsonl` (`f3249dc8`) and fresh `fresh_eval.jsonl` (`53b4ab08`): 0 leaks.
