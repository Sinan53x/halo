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
- grpo
- halo
pretty_name: ComicLoc GRPO v3 (R3 scaling-ablation prompts)
---

# Sinanxv/comicloc-grpo-v3

Round 3 prompt set for Halo's environmental GRPO on the `comicloc` environment, the GRPO side of the
data-scaling ablation (`configs/grpo_env_qwen3_4b_whitecircle_r3.yaml` and
`grpo_env_qwen3_4b_det_r3.yaml`). Source: `data/built-r3/build_manifest.json` (seed 2026).

- **Scene pool:** the same 1,439 train / 174 validation scenes as `comicloc-sft-v3`.
- **Hardening:** 360 adversarial GRPO rows; 20% of prompts carry injected instructions.
- **Result:** the best R3 arm, deterministic-GRPO step 20, scored held-out 0.6243, still below the
  R2 champion (0.6276); R3 WC-GRPO step 60 scored 0.6235. Reports in `eval_results_r3/`.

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
