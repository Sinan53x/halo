#!/usr/bin/env bash
# ComicLoc-Agent keyless eval: the one command in finetune.eval_command / run.command.
#
#   bash scripts/run_full_eval.sh --eval-file SRC [--trained MODEL] [--base MODEL] [--seeds 42,43,44]
#                                 [--output-dir DIR] [-- EXTRA run_eval ARGS...]
#   bash scripts/run_full_eval.sh --eval-file SRC --model MODEL      # score one model only
#
# Scores the base model, then the trained one with a Base-vs-Trained table (--compare-base), through
# `python3 -m comicloc.eval.run_eval`, on the same frozen eval set (SRC: hf://datasets/<repo>/<file>.jsonl, a local
# JSONL, or fresh:<seed>:<count>) and the same seeds. Every API key and the cached HF token are stripped from the
# environment, so it proves it needs none. Installs nothing; writes outside the repository. Called through `bash`.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_MODEL="Qwen/Qwen3-4B-Instruct-2507"
TRAINED_MODEL=""
ONLY_MODEL=""
EVAL_FILE="${COMICLOC_EVAL_FILE:-}"
SEEDS="42,43,44"
OUTPUT_DIR="${COMICLOC_EVAL_OUT:-${TMPDIR:-/tmp}/comicloc-eval}"
EXTRA=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) BASE_MODEL="$2"; shift 2 ;;
    --trained) TRAINED_MODEL="$2"; shift 2 ;;
    --model) ONLY_MODEL="$2"; shift 2 ;;
    --eval-file) EVAL_FILE="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --) shift; EXTRA=("$@"); break ;;
    -h|--help) sed -n '2,11p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "run_full_eval.sh: unknown argument $1 (see --help)" >&2; exit 2 ;;
  esac
done

if [[ -z "$EVAL_FILE" ]]; then
  echo "run_full_eval.sh: pass --eval-file (or set COMICLOC_EVAL_FILE)" >&2
  exit 2
fi
case "$(cd "$(dirname "$OUTPUT_DIR")" 2>/dev/null && pwd)/$(basename "$OUTPUT_DIR")" in
  "$REPO_ROOT"|"$REPO_ROOT"/*) echo "run_full_eval.sh: --output-dir must be outside the repository" >&2; exit 2 ;;
esac
mkdir -p "$OUTPUT_DIR"
cd "$REPO_ROOT"

run_eval() {  # run_eval <model> <report path> [run_eval args...]
  local model="$1" out="$2"; shift 2
  env \
    -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u WHITECIRCLE_API_KEY -u WHITECIRCLE_ENV_ID -u NEBIUS_API_KEY \
    -u OPENROUTER_API_KEY -u FIRECRAWL_API_KEY -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET -u OPENAI_API_KEY \
    -u WANDB_API_KEY \
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_DISABLED=true \
    PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
    "${PYTHON:-python3}" -m comicloc.eval.run_eval \
      --model "$model" --eval-file "$EVAL_FILE" --seeds "$SEEDS" --output "$out" "$@" ${EXTRA[@]+"${EXTRA[@]}"}
}

if [[ -n "$ONLY_MODEL" ]]; then
  run_eval "$ONLY_MODEL" "$OUTPUT_DIR/$(echo "$ONLY_MODEL" | tr '/:' '__').json"
  exit 0
fi

run_eval "$BASE_MODEL" "$OUTPUT_DIR/base.json"
if [[ -n "$TRAINED_MODEL" ]]; then
  run_eval "$TRAINED_MODEL" "$OUTPUT_DIR/trained.json" --compare-base "$OUTPUT_DIR/base.json"
fi
echo "reports: $OUTPUT_DIR"
