# Local inference: ComicLoc-Agent on your own machine

This guide runs `Sinanxv/comicloc-qwen3-4b-r4-champion` locally through `comicloc.pipeline.local_manhwa`. The runner is
standard-library Python. It sends chat requests to an OpenAI-compatible server (Ollama, `llama-server`, or
`mlx_lm.server`), executes the four ComicLoc tools on your machine, and keeps one glossary per episode.

**Before you start:** while the model repos are private you need a Hugging Face token with read
access to `Sinanxv/comicloc-qwen3-4b-r4-champion`, or a local copy of its merged weights. After publication the download is anonymous. Do not put the token in a file you commit.

## Hardware

| Machine | Recommended quantization | Why |
|---|---|---|
| 16 GB M4 Mac Mini | MLX 4-bit or GGUF Q8_0 via Ollama or `llama-server` (Metal) | A 4B model fits comfortably in unified memory with an 8k context. |
| 12 GB NVIDIA GPU | GGUF Q8_0 or fp16 with `-ngl 99` | Full offload fits with an 8k context. |

Sizes are approximate. Measure tokens per second on your machine before you plan a long run.

## Option 1: MLX (Apple Silicon)

```bash
pip install mlx-lm
# Convert and 4-bit quantize the merged checkpoint (needs HF read access):
mlx_lm.convert --hf-path Sinanxv/comicloc-qwen3-4b-r4-champion -q --q-bits 4 --mlx-path ./comicloc-qwen3-4b-mlx
# Serve on the port the runner expects by default for --backend mlx:
mlx_lm.server --model ./comicloc-qwen3-4b-mlx --port 8080
```

Run the runner in another terminal (see [Run it](#run-it)) with `--backend mlx --model ./comicloc-qwen3-4b-mlx`.

## Option 2: Ollama

Ollama imports a GGUF file through a `Modelfile`. First produce a GGUF with llama.cpp. You need `convert_hf_to_gguf.py`
from a llama.cpp checkout and a `llama-quantize` binary built from it.

```bash
# Run from a llama.cpp checkout. <merged_dir> is the local merged HF checkpoint directory.
python convert_hf_to_gguf.py <merged_dir> --outfile comicloc-qwen3-4b-f16.gguf --outtype f16
./llama-quantize comicloc-qwen3-4b-f16.gguf comicloc-qwen3-4b-Q8_0.gguf Q8_0
```

Create `Modelfile` next to the GGUF:

```Modelfile
FROM ./comicloc-qwen3-4b-Q8_0.gguf

# Match the decoding used in the held-out eval (temperature 0.7, top_p 0.8).
PARAMETER temperature 0.7
PARAMETER top_p 0.8
PARAMETER num_ctx 8192
```

The runner sends its own system prompt with each request, so the Modelfile does not set one.

Then register and serve it:

```bash
ollama create comicloc-qwen3-4b -f Modelfile
ollama serve            # if it is not already running; listens on http://localhost:11434
ollama run comicloc-qwen3-4b "Reply with the word ready."   # smoke test
```

Ollama's default model address for the runner is `http://localhost:11434/v1`, so `--backend ollama` needs no URL.

## Option 3: llama-server (llama.cpp, Metal or CUDA)

```bash
./llama-server -m comicloc-qwen3-4b-Q8_0.gguf --port 8080 -ngl 99 -c 8192 --jinja
```

`--jinja` uses the model's chat template, which tool calling needs. `-ngl 99` offloads all layers to the GPU. On a 12 GB
GPU, use `-ngl 99` with Q8_0 or fp16. On a 16 GB Mac, Metal is used automatically.

## Run it

`comicloc.pipeline.local_manhwa` reads ComicScene JSONL or JSON. The eval split is a ready-made example. Use
`--episode-id` to run one episode. `--temperature 0.7` matches the eval. The runner defaults to 0.2.

```bash
# No server needed: built-in two-page dry run (deterministic, no network).
uv run python -m comicloc.pipeline.local_manhwa --demo-dry-run

# One held-out Pepper&Carrot episode through the Ollama model registered above:
uv run python -m comicloc.pipeline.local_manhwa \
  --chapter data/peppercarrot/eval.jsonl \
  --episode-id pc_ep13 \
  --backend ollama \
  --model comicloc-qwen3-4b \
  --temperature 0.7 \
  --max-tool-rounds 8 \
  --out out/pc_ep13_local.json
```

Other backends use the same flags. For `llama-server`, pass `--backend llama-server`. For `mlx_lm.server`, pass
`--backend mlx --model ./comicloc-qwen3-4b-mlx`. Use `--base-url` if your server listens somewhere else.

The command prints a one-line JSON summary (pages, episodes, glossaries). The full result, including each page's
output and tool calls, goes to `--out`.

## Troubleshooting

- **Connection refused:** the server is not running, or it is on a different port. Check `--base-url`.
- **Output is not JSON or misses bubble ids:** lower `--temperature`, raise `--max-tokens`, or check that the chat
  template is on (`--jinja` for `llama-server`).
- **Out of memory on a 16 GB Mac:** use a 4-bit MLX model, or reduce `num_ctx` in the Modelfile.
- **Slow:** Q8_0 on Metal is usually faster than fp16. Check that GPU offload is active (`-ngl 99`).

## Verification scope

The [direct MLX benchmark](EXPERIMENTS.md) ran on all eight pages. The server-based recipes above remain untested end to end. The runner's `--demo-dry-run` path was run and produces its summary without a server.
