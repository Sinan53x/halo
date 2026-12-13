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
- rest-em
- halo
- modal
pretty_name: ComicLoc ReST-EM v4 (deterministic gate)
---

# Sinanxv/comicloc-rest-em-v4-det

Round 4 on-policy ReST-EM set, filtered by the deterministic gate only. It is the ablation for the White Circle
filter in `Sinanxv/comicloc-rest-em-v4-wc`. Source: `data/built-r4/rest_em_pooled_r4_det_manifest.json` (Hub commit
`df2160032b5c`).

- **Rows:** 1,025 train, 127 validation.
- **Train rows by source:** 343 on-policy, 279 gold fallback, 173 R3 synthetic, 107 injection-hardening, 123 replay.
- **Rollouts:** 7,130 pooled from the R2 champion and `r4_sft_ep1`, generated with vLLM on one Modal H200.
- **Gate:** at most 5 turns, at least 1 tool call, composite 0.75 or higher, bubble coverage 0.90 or higher, bubble fit
  0.70 or higher, glossary 0.85 or higher.
- **Result:** `r4_rest_em_det_ep2` scored held-out 0.6152 ± 0.0079, fresh 0.8486 ± 0.0054 and general capability
  1.0000 (`eval_results_r4/r4_rest_em_det_ep2/`).

## License and disclosure

- Pepper&Carrot-derived rows: [Pepper&Carrot](https://www.peppercarrot.com) by David Revoy and contributors,
  **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/), adapted: text was extracted, translated and
  re-lettered. Attribution: "Pepper&Carrot, David Revoy, CC BY 4.0, www.peppercarrot.com".
- Synthetic KR/CN/JA episodes and model-generated trajectories: Apache-2.0.
- Built for the White Circle Halo Competition (track `ft-hf`) with Halo 1.3.0 on one Modal H200. Private on the Hub
  until the final submission.
- Contamination check against the held-out `eval.jsonl` (`f3249dc8`) and fresh `fresh_eval.jsonl` (`53b4ab08`): 0 leaks.
