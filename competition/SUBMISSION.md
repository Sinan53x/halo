# ComicLoc-Agent

**ft-hf · Qwen/Qwen3-4B-Instruct-2507 · @Sinan53x**
Submission branch [Sinan53x/halo, work](https://github.com/Sinan53x/halo/tree/work) · [Demo and writeup](https://huggingface.co/spaces/Sinanxv/comicloc-agent) · [X post](https://x.com/sinanturna_/status/2132257261573570840)

## What changed

A fluent line is still unusable if it spills out of its speech bubble. ComicLoc reads Korean, Chinese or Japanese dialogue, consults a glossary, checks length and continuity, and returns English JSON for a fixed lettering tool. The [eight-page reader](https://huggingface.co/spaces/Sinanxv/comicloc-agent) shows the saved outputs, including a failed page.

Halo SFT and environmental GRPO produced the R2 checkpoint. R4 starts two branches from R2. The first uses White Circle preference pairs directly. The second first learns from filtered rollouts with ReST-EM, then learns from pairs targeting sound effects and policy errors. Both use TRL’s DPOTrainer inside Halo 1.3.0. The submitted model averages the first branch’s second checkpoint and the second branch’s first checkpoint equally.

## Results

We scored 135 language variants from 51 held-out Pepper&Carrot pages with seeds 42, 43 and 44. R4 ran on one Modal H200.

| Model | Held-out composite | Fresh synthetic set (25 scenes) | General capability |
|---|---:|---:|---:|
| Base | 0.2047 | 0.6455 | 0.9861 |
| R4 selected | 0.6360 ± 0.0073 | 0.8405 | 1.0000 |
| R6 follow-up | 0.6375 ± 0.0063 | 0.8456 | 1.0000 |

R6 produced more complete answers within all character limits, 193/405 against R4’s 166/405. Its composite advantage was small. The paired page bootstrap gave a 95% interval of −0.00674 to +0.00960. A blind comparison yielded 22 R4 wins, 21 R6 wins and 17 ties. We kept R4. The reports include regressions and all later trials.

We repeated the 135 scenes on H200 with staged weights (base 0.2034, R4 0.6391) and with public downloads and no credentials (base 0.2024, R4 0.6383). On 100 new synthetic scenes frozen before scoring, base scored 0.7380 and R4 scored 0.8458. R4 passed all 75 instruction-injection trials across the three seeds, compared with 51 for base. The 100 scenes share a generator with earlier tests and repeat some lines. They give a narrower check than a new comic series would. See [the reruns and local benchmark](../docs/EXPERIMENTS.md).

## Reproduce

```bash
bash scripts/run_full_eval.sh --eval-file hf://datasets/Sinanxv/comicloc-scenes/eval.jsonl --trained Sinanxv/comicloc-qwen3-4b-r4-champion
```

The command scores both checkpoints without API keys. To retrain R4 from R2, follow [training and replay](../docs/REPRODUCE.md) before running `finetune.command`. Run `python3 scripts/restore_reports.py` to verify and extract the saved reports in `evidence/`. See [diagnostics](../docs/DIAGNOSTICS.md) for the scoring checks.

## Credits and limits

White Circle supplied training signals and diagnostic audits. Modal and HF Jobs ran training. OpenAI and OpenRouter supplied synthetic examples, critics and comparisons. Tavily and Firecrawl helped build a separate reference lexicon. The artwork and source text come from [David Revoy and Pepper&Carrot contributors](https://www.peppercarrot.com), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We aligned the dialogue and rendered new lettering.

The model sees extracted text. Scans and commercial comics are untested. Reference overlap penalizes alternative spellings for sound effects. The small general check cannot establish broad capability retention.

## Acknowledgment

- Rules read and accepted by: @Sinan53x, 2026-12-08
