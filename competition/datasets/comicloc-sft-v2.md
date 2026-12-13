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
pretty_name: ComicLoc SFT v2 (R2 LoRA warmup)
---

# Sinanxv/comicloc-sft-v2

Round 2 supervised warmup set for ComicLoc-Agent: multi-turn tool-use trajectories that end in strict
JSON translations, in the `messages`/`tools` chat format consumed by `scripts/training/sft.py`
(`configs/sft_qwen3_4b_lora_r2.yaml`). Source: `data/built-r2/build_manifest.json` (seed 2026).

- **Scene pool:** 791 train and 102 validation whole-episode scenes (the 135-scene `eval.jsonl` split
  of `Sinanxv/comicloc-scenes` stays held out).
- **Composition:** whole-episode Pepper&Carrot scenes expanded with Chinese and Japanese page
  variants, plus frozen synthetic KR/CN manhwa episodes (OpenAI `gpt-4.1-mini`), 244 self-repair
  rows, 85 adversarial injection-hardening rows (10% of SFT) and a 12% replay share.
- **Result:** the epoch-2 merged checkpoint `comicloc-r2-sft-ep2-merged` scored held-out
  0.6051 ± 0.0076 and initialized both R2 GRPO arms (`eval_results_r2/`).

## License and disclosure

- Pepper&Carrot-derived rows: [Pepper&Carrot](https://www.peppercarrot.com) by David Revoy and
  contributors, **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/), adapted: text was
  extracted, translated and re-lettered. Attribution: "Pepper&Carrot, David Revoy, CC BY 4.0,
  www.peppercarrot.com".
- Synthetic KR/CN/JA episodes and model-generated trajectories: Apache-2.0.
- Built for the White Circle Halo Competition (track `ft-hf`) with Halo 1.3.0 on HF Jobs. Private on
  the Hub until the final submission.
- Contamination check against the held-out `eval.jsonl` (`f3249dc8`) and fresh `fresh_eval.jsonl`
  (`53b4ab08`): clean.
