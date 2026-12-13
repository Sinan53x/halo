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
pretty_name: ComicLoc GRPO v2 (R2 environmental prompts)
---

# Sinanxv/comicloc-grpo-v2

Round 2 prompt set for Halo's environmental GRPO on the custom `comicloc` environment
(`configs/grpo_env_qwen3_4b_whitecircle_r2.yaml` and its deterministic ablation
`grpo_env_qwen3_4b_det_r2.yaml`, which differ only in `rewards` and `output_dir`). Each row is a comic
page's bubbles and SFX rendered as the environment's prompt; rewards are computed by the environment
and, for the WC arm, one White Circle `view: full` trajectory policy term. Source:
`data/built-r2/build_manifest.json` (seed 2026).

- **Scene pool:** the same 791 train / 102 validation scenes as `comicloc-sft-v2`.
- **Hardening:** 198 adversarial GRPO rows; 20% of prompts carry injected instructions the reward
  terms check the model isolates.
- **Result:** the WC arm's step-40 merge became the Round 2 champion
  `Sinanxv/comicloc-qwen3-4b` (held-out 0.6276 ± 0.0069); the deterministic arm's step-40 merge is
  `Sinanxv/comicloc-qwen3-4b-det-grpo` (0.6233 ± 0.0149). Reports in `eval_results_r2/`.

## License and disclosure

- Pepper&Carrot-derived rows: [Pepper&Carrot](https://www.peppercarrot.com) by David Revoy and
  contributors, **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/), adapted: text was
  extracted, translated and re-lettered. Attribution: "Pepper&Carrot, David Revoy, CC BY 4.0,
  www.peppercarrot.com".
- Synthetic KR/CN/JA episodes: Apache-2.0.
- Built for the White Circle Halo Competition (track `ft-hf`) with Halo 1.3.0 on HF Jobs. Private on
  the Hub until the final submission.
- Contamination check against the held-out `eval.jsonl` (`f3249dc8`) and fresh `fresh_eval.jsonl`
  (`53b4ab08`): clean.
