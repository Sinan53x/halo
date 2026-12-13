---
title: "ComicLoc-Agent: a 4B comic lettering agent"
emoji: 📚
colorFrom: indigo
colorTo: pink
sdk: static
app_file: dist/index.html
pinned: false
license: apache-2.0
short_description: "KR/ZH/JA→EN comic bubbles with tools. Qwen3-4B, Halo."
tags:
  - halo
  - white-circle
  - grpo
  - dpo
  - comic-localization
  - qwen3
---

# ComicLoc-Agent

A tool-using Qwen3-4B agent that translates the Korean, Chinese and Japanese text on a comic page into English that
fits each bubble. It returns strict JSON, one line per bubble ID, which a fixed renderer letters back onto the art.
Team lead: [@Sinan53x](https://github.com/Sinan53x). Built for the White Circle Halo Competition.

**Judged model:** `Sinanxv/comicloc-qwen3-4b-r4-champion` (Round 4, an equal weight blend of two DPO checkpoints).

| Held-out Pepper&Carrot scenes (135 scenes, 51 pages, seeds 42/43/44) | Base Qwen3-4B | **R4 (judged)** |
|---|---:|---:|
| Composite score (0 to 1) | 0.2047 | **0.6360 ± 0.0073** |
| Answers with valid JSON | 22.2% | 87.4% |
| Complete outputs, every line within its character limit | 67/405 | 166/405 |
| 25 newer KR/ZH scenes, composite | 0.6455 | 0.8405 |
| 24-item general-capability check | 0.9861 | 1.0000 |

The app opens on held-out pages. Switch between original, base and trained, zoom a bubble, and read its source, the
human reference and its character limit. A blank bubble means the model gave no usable answer for it. The three
showcase pages were chosen because the base model failed them, and the app labels them so.

## If the app does not load

Everything below is also in the app's **Writeup** tab. To run the app on your machine without a network connection
after download:

```bash
git clone https://huggingface.co/spaces/Sinanxv/comicloc-agent && cd comicloc-agent
python3 -m http.server 8000 --directory dist      # then open http://localhost:8000
```

The page makes no API calls. Offline it falls back to system fonts. Every output it shows is a saved prediction
from the evaluation reports.

### One page, before and after

Pepper&Carrot episode 24, page 6, Korean, eval seed 44. The base model returned no parseable JSON, so all 15 slots
stay blank. R4 filled all 15. Fourteen fit their limits.

| ID | Source | Human reference | Limit | R4 output |
|---|---|---|---:|---|
| b02 | 조금 있다가 백리향이랑, 카옌이랑 커민 대모님들 모시고 … | I'll be back in a few minutes with Thyme, Cayenne and Cumin. | 68 | I'll be back with Thyme, Cayenne, and Cumin godmothers soon. |
| b03 | 내가 올 때까지 저 나무에다 아무 짓도 하지 마, 알겠 … | Don't do anything with that tree until I get back, OK? | 72 | Don't touch that tree until I get back, okay? |
| s01 | 푸르르 | BRRrrr | 8 | Frrr |
| s07 | 슈우욱!! | Shroof!! | 10 | Shhooow!! (marked overflow) |

The sound effects show the weak spot. "Frrr" is a reasonable effect, but it shares little text with "BRRrrr", so
the overlap metric gives it little credit.

A failure on episode 26, page 2 (seed 42): R4 answered every slot but overflowed 4 of 13. Both 통 effects
(reference "BOING") became "Bang!", and "I so love books!" became a flat repeat, "Books are great!".

### How the agent works

The agent has four deterministic tools: `lookup_glossary`, `update_glossary`, `check_bubble_fit` and
`check_continuity`. On episode 16, page 4 it tries "I recommend you engage in bold conversation." for bubble b02.
The fit tool reports 44 characters against a 32-character limit. The agent revises to "I recommend boldness." (21
characters), records 현자 → "the Sage" in the glossary and returns JSON. The tool results are real outputs. The
evaluation reports keep only turn and call counts, not message bodies, so the assistant turns in the trace are a
replay built around the real final answer. The app labels it as a reconstruction.

### Training

| Round | Method | Where |
|---|---|---|
| R1–R2 | LoRA SFT, then Halo's environmental GRPO on a custom `comicloc` environment. The reward combines deterministic checks (JSON, coverage, fit, glossary, leftover source script, SFX, injected-instruction isolation) with one White Circle policy term over the whole trajectory. | Halo on Hugging Face Jobs (RTX 6000 PRO) |
| R3 | Scaling study: 120 more synthetic episodes and 9 arms. No arm beat R2 on the composite. | Halo on Hugging Face Jobs |
| R4 | Two branches from Round 2: DPO on White Circle preference pairs (iteration 1), and ReST-EM on 11,408 filtered rollouts followed by DPO (iteration 2), then an equal blend of the two. A GPT-4.1-distilled SFT model supplied some rollouts. Merges used Halo. DPO used TRL's `DPOTrainer` inside the Halo image. | Modal, one H200, `halo:hopper-1.3.0`; eval on `halo:vllm-0.32.0-1.3.0` |
| R5–R6 | Follow-up DPO on Modal: R5 with 1,173 pairs including Claude Sonnet 5.5 teacher answers aimed at SFX; R6 with 558 bubble-fit pairs. The R6 blend averages R5-A checkpoint 280 and R6-B checkpoint 136. | Modal |

**Why R4 and not R6.** The R6 blend scores 0.6375 held-out and 0.8456 on the 25 newer scenes, with 193/405 complete
within-limit outputs. A paired bootstrap over pages gives R6 minus R4 = +0.00153, with an approximate 95% interval of
−0.00674 to +0.00960. The difference is not distinguishable from zero, and R6 has no verified public checkpoint, so
R4 is the judged model. A Round 3 checkpoint reached 203/405 complete within-limit outputs with a lower composite.

### Other checks

- **Blind comparison.** Three models compared anonymous R4 and R6 answers on the same 60 scenes at seed 42. R4 won 22, R6 won 21 and 17 were ties, including four split decisions. The judges saw the source and both translations without a reference answer.

- **Live White Circle audit**, 60 held-out answers, seed 42: R2 75.0% pass, R4 ReST-EM 88.3%, DPO iteration 1 80.0%,
  DPO iteration 2 83.3%, judged R4 blend 78.3%. The blend passes less often than its parents. The audit is a
  diagnostic. The official evaluation needs no key.
- **Frontier reference**, same 60 held-out and 25 newer scenes, seed 42: Claude Sonnet 5.5 0.6719 / 0.9175, GPT-4.1
  0.6375 / 0.9014, R4 0.6231 / 0.8453, Gemini 4 Hydrogen 0.5607 / 0.9137. The frontier models lead on newer scenes.
- **Sound effects** are the weakest part. R4 filled all but 12 of 696 SFX slots, and 513 had low overlap with the
  reference. The overlap rule can penalize a plausible alternative spelling. It cannot tell whether the sound suits the panel.

### Episode 37

The reader tab shows all eight pages of *The Tears of the Phoenix* (81 bubbles, 6 SFX), all from the held-out split,
using R4 outputs from eval seed 42. R4 passed the scene checks on seven pages. The eighth page failed the adequacy check.

## Two additional checks

On a second H200 run with staged weights, base scored 0.2034 and R4 scored 0.6391 on the same 135 scenes. We then checked 100 new synthetic scenes frozen before scoring. Base scored 0.7380 and R4 scored 0.8458. R4 passed all 75 instruction-injection trials across the three seeds, compared with 51 for base. The 100 scenes share a generator with earlier tests and repeat some lines. They give a narrower check than a new comic series would.

On an Apple M4, a 4-bit MLX copy ran all eight Episode 37 pages in 7 minutes 6 seconds. All 72 tool calls succeeded. All eight answers parsed, but only three filled every requested line within its length limit. This separate greedy run used quantized weights. The reader shows the original H200 outputs.

## Limitations

- Korean, Chinese and Japanese to English only. Tested on Pepper&Carrot pages and synthetic KR/ZH manhwa, not on
  scanned commercial comics.
- Text extraction and lettering are fixed pipeline steps. The model reads extracted text and does not see the image.
- The held-out set has seven episodes and was used repeatedly for model selection, so small differences between
  checkpoints are exploratory. The 25-scene set comes from familiar templates.
- The complete-output count measures editing workload only roughly. It checks IDs, nonempty text and length, not
  translation quality or rendered geometry.
- White Circle is used at training time and needs an account. The evaluation does not.

## Reproduce

One GPU, no API key. From the project files on the `work` branch of the public fork (setup in `docs/REPRODUCE.md`),
this scores base and trained on seeds 42, 43 and 44:

```bash
bash scripts/run_full_eval.sh --eval-file hf://datasets/Sinanxv/comicloc-scenes/eval.jsonl --trained Sinanxv/comicloc-qwen3-4b-r4-champion
```

The full recipe, including data revisions, seeds, images, training commands and merges, is in
[`docs/REPRODUCE.md`](https://github.com/Sinan53x/halo/blob/work/docs/REPRODUCE.md). To rebuild this Space:
`bash hf_space/sync_from_demo.sh`.

- Code: [github.com/Sinan53x/halo](https://github.com/Sinan53x/halo), branch `work`
- Model: [Sinanxv/comicloc-qwen3-4b-r4-champion](https://huggingface.co/Sinanxv/comicloc-qwen3-4b-r4-champion)
- Evaluation data: [Sinanxv/comicloc-scenes](https://huggingface.co/datasets/Sinanxv/comicloc-scenes)
- Replay data: [Sinanxv/comicloc-r4-replay](https://huggingface.co/datasets/Sinanxv/comicloc-r4-replay)
- This Space: [Sinanxv/comicloc-agent](https://huggingface.co/spaces/Sinanxv/comicloc-agent)

## Platforms used

| Platform | Use | Quantity |
|---|---|---|
| Halo (White Circle) | Training framework and container images | R1–R3 SFT and environmental GRPO; R4 SFT, merges and evaluation images |
| Modal | R4–R6 training, rollouts and evaluation | One H200; 11,408 on-policy rollouts; 18 R4 evaluation reports |
| Hugging Face | R1–R3 compute, datasets, models, this Space | 54 evaluation reports on HF Jobs |
| White Circle | Policy term in the R2 reward, R4 ReST-EM filter and DPO labels, two audits | 2,968 reward verdicts; 425 ReST-EM candidates screened |
| OpenAI | Synthetic episodes (gpt-4.1-mini, gpt-4.1), R4 distillation teacher, frontier reference | 180 episodes; USD 18.49 for distillation |
| OpenRouter | Synthetic-data critics, blind jury, frontier reference, R5 Claude Sonnet 5.5 teacher | R2 jury USD 2.56, R4 vs R6 jury USD 1.38, frontier USD 4.87; teacher USD 3.44 |
| Firecrawl, Tavily | SFX and register lexicon shown in the app (not used in training) | 47 pages scraped; 15 queries |

## Credits and licenses

- **Pepper&Carrot** by David Revoy and contributors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
  <https://www.peppercarrot.com>. Comic pages, their Korean, Chinese and Japanese translations and the English
  references come from the project. Our derived text and renders are shared under CC BY 4.0.
- **Qwen3-4B-Instruct-2507** by the Qwen team, Apache 2.0.
- **Halo** by White Circle. **TRL**, **PEFT** and **vLLM**, Apache 2.0.
- Synthetic manhwa episodes are Apache 2.0, as recorded in their generation manifests.
- Code and this Space are Apache 2.0.

The Space makes no White Circle or other third-party API calls.

## Software and fonts

The static build includes the MIT notices for React, React DOM and Scheduler and the SIL Open Font Licenses for Instrument Sans, Fraunces, Bricolage Grotesque, IBM Plex Mono and Comic Neue under [dist/licenses](dist/licenses). The lexicon lists source links per entry. The reference-page archive is excluded.
