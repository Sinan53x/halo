# Independent checks after model selection

The judged checkpoint is the 50/50 R4 blend. The selection set was reused across training rounds. We kept the original three-seed mean as the submitted score and froze the extra scenes before the new run.

## Keyless inference on one H200

We repeated the original evaluation twice on Modal, first with staged files and then from a clean checkout of `b4734e65` with an empty Hugging Face cache. The second repeat downloaded both models and the frozen scenes from the public Hub. Neither run gave the scorer API credentials. Both used seeds 42, 43 and 44 for each model.

| Test | Base | R4 | Elapsed for both |
|---|---:|---:|---:|
| Original 135 scenes | 0.2047 | 0.6360 ± 0.0073 | Original report |
| Same 135 scenes, staged files | 0.2034 ± 0.0022 | 0.6391 ± 0.0093 | 370 s |
| Same 135 scenes, public downloads | 0.2024 ± 0.0041 | 0.6383 ± 0.0054 | 419 s |
| 100 additional synthetic scenes | 0.7380 ± 0.0027 | 0.8458 ± 0.0041 | 198 s |

Spreads are standard deviations across three decoding seeds. Rerunning the same prompts tests repeatability. It adds no independent scenes.

The additional set contains 50 Korean and 50 Chinese scenes. The [overlap checks](../data/confirmation/checks.json) found zero exact dialogue matches against the exclusion set of 3,376 earlier scenes. Lines repeat within the new set, especially sound effects. Both synthetic tests use the same generator and the new set covers no Japanese. The injection check covers 25 scenes repeated across three seeds, with 51/75 passes for base and 75/75 for R4. The result describes those particular prompts.

[Summary and per-seed metrics](../data/release_eval.json) include the SHA-256 of each decompressed report in [evidence/h200](../evidence/h200). Check the archived bytes from the repository root with Python 3.11 or later.

```bash
python3 - <<'PY'
import gzip, hashlib, json, pathlib
for tag, meta in json.load(open('data/release_eval.json'))['runs'].items():
    payload = gzip.decompress(pathlib.Path('evidence/h200', tag + '.json.gz').read_bytes())
    assert hashlib.sha256(payload).hexdigest() == meta['sha256']
    r = json.loads(payload)
    assert r['keyless'] and r['per_seed'] == meta['per_seed']
    print(tag, round(r['primary_mean'], 4))
PY
```

The [main reproduction guide](REPRODUCE.md) gives the public evaluation command. To score the additional set, use the following evaluation file with that same command. The saved dataset revision is `a4b96bb5317f65677fb69e156fdfa7899c32e5cd` and its canonical row digest begins with `9453279078`.

```bash
hf download Sinanxv/comicloc-confirmation-100 confirmation.jsonl --repo-type dataset \
  --revision a4b96bb5317f65677fb69e156fdfa7899c32e5cd --local-dir /tmp/comicloc-confirmation
bash scripts/run_full_eval.sh --eval-file /tmp/comicloc-confirmation/confirmation.jsonl \
  --trained Sinanxv/comicloc-qwen3-4b-r4-champion --output-dir /tmp/comicloc-confirmation/scores
```

## Direct 4-bit inference on an Apple M4

The [Episode 37 log](../data/mlx_episode37.json) contains greedy decoding from locally quantized weights. Eight pages took 426 seconds plus 1.1 seconds for lazy model loading. MLX reported a 3.49 GB peak. All 72 calls returned without tool errors and all eight final responses parsed. Only pages 1–3 met the [complete output rule](DIAGNOSTICS.md). This check measures tool execution and editing work. It cannot establish translation accuracy or equivalence to the original model. A separate [three-scene smoke test](../data/mlx_smoke.json) had one failure at the turn limit.

After restoring the scene files as in the reproduction guide, use a Python 3.12 environment on Apple Silicon with the project dependencies. While the model repo is private the download requires a Hugging Face token with read access.

```bash
python -m pip install mlx-lm==0.32.2 mlx==0.32.5
hf download Sinanxv/comicloc-qwen3-4b-r4-champion --revision 38d4c467cc9c7b90fa83f996e54f9d46747da207 \
  --include '*.safetensors' '*.json' '*.jinja' '*.txt' --exclude 'original_adapter_config/*' --local-dir ./r4
mlx_lm.convert --hf-path ./r4 --mlx-path ./r4-mlx -q --q-bits 4
PYTHONPATH=. python scripts/benchmark_mlx.py ./r4-mlx --episode37 --out /tmp/comicloc-episode37.json
```

## Static reader

Run `npm ci` in `demo-app`, then run `bash hf_space/sync_from_demo.sh` from the repository root. This builds from the bundled, saved outputs and copies the static site into `hf_space/dist`. It does not upload anything. The judge can inspect saved answers without a model server. The visual comparison pages were deliberately selected for base failures. The full episode preserves a failure by the trained model as well.
