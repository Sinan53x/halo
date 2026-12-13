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
pretty_name: ComicLoc DPO v6 (bubble-fit tightfit, White Circle screened)
---

# Sinanxv/comicloc-dpo-v6-tightfit-wc

Round 6 preference pairs targeting bubble fit: chosen answers keep every line inside its character
budget without dropping meaning. Source: `data/built-r6/dpo_tightfit_wc_r6_manifest.json` (Hub commit
`330edfe6add7`).

- **Pairs:** 558 in total (544 train, 14 test) over 366 scenes.
- **Pair types:** 306 bubble-fit tighten, 136 fit self-repair rescue, 44 score-margin high-fit, 57
  White Circle policy, 15 SFX-and-adequacy guard.
- **Mean score / fit:** chosen 0.8598 score at 0.9665 bubble fit, rejected 0.7015 score at 0.5682
  bubble fit.
- **White Circle screen:** 90 live checks, 270 events, 0 retries against policy `8172f538`.
- **Result:** tightfit arms trained from R4 and R5-A, then blended. The best blend,
  `r6_soup_r5a_50_r6b_50` (equal parts R5-A checkpoint 280 and R6-B checkpoint 136), scored held-out
  0.6375 ± 0.0063, fresh 0.8456 and general capability 1.0000, and passed the strict all-lines-fit
  check on 193/405 answers vs R4's 166/405. A paired bootstrap put R6 - R4 at +0.00153 (approx. 95%
  CI -0.00674..+0.00960), within noise, so R4 stays the judged checkpoint. Reports in
  `eval_results_r6/`.

## License and disclosure

- Pepper&Carrot-derived rows: [Pepper&Carrot](https://www.peppercarrot.com) by David Revoy and
  contributors, **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/), adapted: text was
  extracted, translated and re-lettered. Attribution: "Pepper&Carrot, David Revoy, CC BY 4.0,
  www.peppercarrot.com".
- Synthetic KR/CN/JA episodes and model-generated trajectories: Apache-2.0.
- Built for the White Circle Halo Competition (track `ft-hf`) with Halo 1.3.0 on one Modal H200.
  Private on the Hub until the final submission.
- Contamination check against the held-out `eval.jsonl` (`f3249dc8`) and fresh `fresh_eval.jsonl`
  (`53b4ab08`): 0 leaks.
