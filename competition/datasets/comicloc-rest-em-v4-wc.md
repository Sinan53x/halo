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
pretty_name: ComicLoc ReST-EM v4 (White Circle filtered)
---

# Sinanxv/comicloc-rest-em-v4-wc

Round 4 on-policy ReST-EM set. It uses the same rollouts and deterministic gate as `comicloc-rest-em-v4-det`, and
adds a live White Circle v2 policy filter (`8172f538`) over each candidate trajectory. Source:
`data/built-r4/rest_em_pooled_r4_wc_manifest.json` (Hub commit `e855d3d54a61`).

- **Rows:** 1,022 train, 127 validation.
- **Train rows by source:** 311 on-policy, 286 gold fallback, 195 R3 synthetic, 107 injection-hardening, 123 replay.
- **White Circle filter:** 425 candidates checked live, 1,275 events, 0 retries, 0 errors, 100% coverage. 65 were
  flagged and rejected (15.3%).
- **Result:** `r4_rest_em_wc_ep2` scored held-out 0.6246 ± 0.0007, +0.0094 over the deterministic ablation with 12x
  tighter seed std. It scored fresh 0.8428 ± 0.0053 and general capability 1.0000. It also has the highest live
  White Circle pass rate of the audited arms, 88.3% (`data/wc_audit_report_r4.json`).
- A Qwen/Qwen3-8B probe trained on this set scored 0.000 valid JSON because of default `<think>` output, so it is a
  negative result.

## License and disclosure

- Pepper&Carrot-derived rows: [Pepper&Carrot](https://www.peppercarrot.com) by David Revoy and contributors,
  **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/), adapted: text was extracted, translated and
  re-lettered. Attribution: "Pepper&Carrot, David Revoy, CC BY 4.0, www.peppercarrot.com".
- Synthetic KR/CN/JA episodes and model-generated trajectories: Apache-2.0.
- Built for the White Circle Halo Competition (track `ft-hf`) with Halo 1.3.0 on one Modal H200. Private on the Hub
  until the final submission.
- Contamination check against the held-out `eval.jsonl` (`f3249dc8`) and fresh `fresh_eval.jsonl` (`53b4ab08`): 0 leaks.
