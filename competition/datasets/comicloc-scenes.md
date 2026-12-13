---
license:
- cc-by-4.0
- apache-2.0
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
- halo
pretty_name: ComicLoc canonical scenes
---

# Sinanxv/comicloc-scenes

Canonical frozen ComicLoc scene rows for the **White Circle Halo Competition**. This is the shared
scene pool and the evaluation source for every ComicLoc-Agent checkpoint: `train.jsonl`, `val.jsonl`
and `eval.jsonl` are byte-for-byte copies of the frozen whole-episode source splits, and
`fresh_eval.jsonl` is the frozen procedural fresh-eval set generated with seed 2026 and verified to
have zero exact line overlap, zero scene ID clash and zero over-threshold shingle overlap with train.
`contamination_report.json` holds the exact/near-duplicate and metadata audit evidence.

## Files

- `train.jsonl`: 575 rows
- `val.jsonl`: 78 rows
- `eval.jsonl`: 135 rows, the held-out headline split (sha256 `f3249dc8`), whole held-out episodes
- `fresh_eval.jsonl`: 25 rows, unseen generated KR/ZH scenes (sha256 `53b4ab08`)
- `contamination_report.json`

The held-out split contains 135 language-specific scenes from 51 distinct pages across seven
episodes. Splits are by whole episode: no episode appears in two splits.

## License and disclosure

- Pepper&Carrot scenes: [Pepper&Carrot](https://www.peppercarrot.com) by David Revoy and contributors,
  **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/), adapted: text was extracted,
  translated and re-lettered. Attribution: "Pepper&Carrot, David Revoy, CC BY 4.0,
  www.peppercarrot.com".
- Fresh eval scenes are original procedural text from `comicloc.eval.fresh_eval_gen`, released for
  evaluation use with the same repository attribution.
- Built for the White Circle Halo Competition (track `ft-hf`). Private on the Hub until the final
  submission.
