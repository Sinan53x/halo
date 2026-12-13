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
pretty_name: ComicLoc DPO v5 (Sonnet teacher + SFX, White Circle screened)
---

# Sinanxv/comicloc-dpo-v5-sonnet-sfx-wc

Round 5 preference pairs for the measured follow-up round (not the judged checkpoint). Chosen sides
mix on-policy student wins, a Claude Sonnet 5.5 teacher's stronger trajectories, and SFX-targeted
rescues. Source: `data/built-r5/dpo_sonnet_sfx_wc_r5_manifest.json` (Hub commit `3a82d35ab723`).

- **Pairs:** 1,173 in total (1,114 train, 59 test) over 630 scenes, plus 199 SFT rows.
- **Pair types:** 361 prose-and-fit margin, 256 SFX-coverage gap, 180 sonnet-teacher-vs-student, 170
  adequacy-or-JSON failure, 78 White Circle policy, 68 lexicon SFX drill, 60 gold SFX rescue.
- **Mean score:** chosen 0.8105, rejected 0.4849.
- **Teacher:** `anthropic/claude-sonnet-5.5` via OpenRouter, 160 scenes attempted and completed at
  seed 501, temperature 0.7, at most 6 turns; USD 3.44 billed
  (`data/built-r5/sonnet_teacher_manifest.json`; mean teacher score 0.6233 vs the 4B student's 0.5588
  on the same scenes).
- **White Circle screen:** 748 live checks, 2,244 events, 0 retries against policy `8172f538`.
- **Result:** LoRA and full RPO arms (TRL `DPOTrainer` with `rpo_alpha`) from the R4 soup and the
  WC-ReST-EM checkpoint, plus three soups, peaked at 0.6335 held-out (`r5_soup_ep1_5050`), below the
  judged R4 soup's 0.6360; best fresh 0.8515 (`r5_lora_rpo_from_soup_ep2`). Reports in
  `eval_results_r5/`.

## License and disclosure

- Pepper&Carrot-derived rows: [Pepper&Carrot](https://www.peppercarrot.com) by David Revoy and
  contributors, **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/), adapted: text was
  extracted, translated and re-lettered. Attribution: "Pepper&Carrot, David Revoy, CC BY 4.0,
  www.peppercarrot.com".
- Synthetic KR/CN/JA episodes and model-generated trajectories (student and teacher): Apache-2.0.
- Built for the White Circle Halo Competition (track `ft-hf`) with Halo 1.3.0 on one Modal H200.
  Private on the Hub until the final submission.
- Contamination check against the held-out `eval.jsonl` (`f3249dc8`) and fresh `fresh_eval.jsonl`
  (`53b4ab08`): 0 leaks.
