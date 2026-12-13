#!/usr/bin/env bash
# ComicLoc-Agent round 4 on Modal (Halo 1.3.0 images, whitehalo inside the container; scripts/modal_app.py).
#
#   bash scripts/launch_modal.sh <stage> [--execute] [--gpu H200|B200] [--base-model ID] [options]
#   stages:
#     plan            cost of the whole Modal R4 chain and the budget verdict
#     sft-r4          Halo SFT of configs/sft_qwen3_4b_lora_r4.yaml -> /outputs/comicloc-r4-sft (epoch 1 + 2 adapters)
#     sft             the round 1 config (/outputs/comicloc-sft)
#     merge           --adapter <dir> --dst <dir>: streaming merge in /tmp, copied to /outputs/<dst>, marker last
#     eval            [--model ID|/outputs/<dir>] [--tag T] [--seeds 42,43,44]: eval.jsonl + fresh_eval.jsonl +
#                     general_cap on 1 GPU, keyless -> /outputs/eval_r4/<tag>/
#     sync-eval       [--sync-dir DIR]: modal volume get of /eval_r4 (no GPU, no cost)
#     upload-private  --model /outputs/<merged dir> --repo-id <ns>/<name>: private Hub repo + model card
#     grpo-det-r4 | grpo-wc-r4 | grpo-det | grpo-wc   refused: not a Modal stage (see below)
#
# Dry run by default: prints the cost estimate, the budget check and the exact `modal run` command; --execute runs it.
# --gpu H200 (default, halo:hopper-1.3.0) or B200 (halo:blackwell-1.3.0); eval uses halo:vllm-0.32.0-1.3.0 on either.
# --base-model Qwen/Qwen3-4B-Instruct-2507 (default) or Qwen/Qwen3-8B (GPU stage timeouts double).
#
# Environmental GRPO is not a Modal stage: Halo's human-docs/modal.md has no Modal recipe for it. The patched vLLM
# rollout server and the trainer ship in different images, so they need two containers, and Halo 1.3.0 weight-sync
# rendezvous is IPv4-only while Modal's cross-container i6pn network is IPv6-only. Use scripts/launch_hf_jobs.sh.
#
# Needs: `uv tool install modal && modal setup` (or MODAL_TOKEN_ID / MODAL_TOKEN_SECRET), the Modal secret
#   modal secret create huggingface-secret HF_TOKEN=...
# and HF_NAMESPACE (dataset owner) exported or in .env.
#
# Budget guard (Modal credits, separate from the HF ledger): COMICLOC_MODAL_BUDGET_USD (default 200) and
# COMICLOC_MODAL_SPENT_USD (default 0); a stage whose worst case (GPUs x timeout x rate) would exceed the budget is
# refused. Rates: MODAL_H200_USD (4.54/GPU-h), MODAL_B200_USD (6.25/GPU-h), MODAL_CPU_USD (0.50/h for the 4-core
# 32 GiB merge container), Modal list prices; check https://modal.com/pricing.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_launch_common.sh"

STAGE="${1:-plan}"; shift || true
[[ "$STAGE" == -h || "$STAGE" == --help ]] && { sed -n '2,31p' "${BASH_SOURCE[0]}"; exit 0; }
EXECUTE=0; GPU="${COMICLOC_MODAL_GPU:-H200}"; MODEL_BASE="$BASE_MODEL"
ADAPTER=""; DST=""; EVAL_MODEL=""; TAG=""; SEEDS="42,43,44"; REPO_ID=""
SYNC_DIR="${TMPDIR:-/tmp}/comicloc-eval_r4"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --execute) EXECUTE=1; shift ;;
    --gpu) GPU="$2"; shift 2 ;;
    --base-model) MODEL_BASE="$2"; shift 2 ;;
    --adapter) ADAPTER="$2"; shift 2 ;;
    --dst) DST="$2"; shift 2 ;;
    --model) EVAL_MODEL="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --repo-id) REPO_ID="$2"; shift 2 ;;
    --sync-dir) SYNC_DIR="$2"; shift 2 ;;
    --experimental-modal-grpo)
      echo "Modal GRPO was removed: Halo rendezvous is IPv4-only and Modal i6pn is IPv6-only." >&2
      echo "Use bash scripts/launch_hf_jobs.sh grpo-det (or grpo-wc)." >&2
      exit 2 ;;
    -h|--help) sed -n '2,31p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown argument $1 (see --help)" >&2; exit 2 ;;
  esac
done

load_dotenv
case "$GPU" in
  H100) RATE="${MODAL_H100_USD:-3.95}" ;;
  H200) RATE="${MODAL_H200_USD:-4.54}" ;;
  B200) RATE="${MODAL_B200_USD:-6.25}" ;;
  *) echo "--gpu must be H100, H200 or B200 (got '$GPU')" >&2; exit 2 ;;
esac
case "$MODEL_BASE" in
  Qwen/Qwen3-4B-Instruct-2507) SCALE=1 ;;
  Qwen/Qwen3-8B) SCALE=2 ;;
  *) echo "--base-model must be Qwen/Qwen3-4B-Instruct-2507 or Qwen/Qwen3-8B (got '$MODEL_BASE')" >&2; exit 2 ;;
esac
CPU_RATE="${MODAL_CPU_USD:-0.50}"
# budget_guard reads COMICLOC_BUDGET_USD / COMICLOC_SPENT_USD; on Modal they carry the Modal ledger.
export COMICLOC_BUDGET_USD="${COMICLOC_MODAL_BUDGET_USD:-200}" COMICLOC_SPENT_USD="${COMICLOC_MODAL_SPENT_USD:-0}"

# Modal stages, ahead of the shared rows (stage_field takes the first match). Caps equal scripts/modal_app.py
# CAP_HOURS (the function timeouts); GPU stages scale with the base model.
s() { awk -v a="$1" -v b="$SCALE" 'BEGIN { printf "%g", a * b }'; }
#            stage            gpus expected_h  cap_h
STAGE_PLAN=( "sft             1    $(s 0.75)   $(s 1.5)"
             "sft-r4          1    $(s 0.75)   $(s 1.5)"
             "merge           0    0.25        0.5"
             "eval-r4         1    $(s 0.25)   $(s 1.0)"
             "upload-private  0    0.1         0.5"
             "${STAGE_PLAN[@]}" )

modal_budget_guard() {
  budget_guard "$1" || { echo "Modal ledger: COMICLOC_MODAL_SPENT_USD / COMICLOC_MODAL_BUDGET_USD" >&2; exit 1; }
}

grpo_refusal() {
  local stage="$1" base="${1%-r4}"
  echo "$stage on Modal is disabled: Halo 1.3.0 rendezvous resolves IPv4 only (socket.gethostbyname)," >&2
  echo "while Modal cross-container i6pn is IPv6-only, and human-docs/modal.md has no environmental GRPO recipe" >&2
  echo "(the vLLM rollout server and the trainer ship in different images). Use the documented two-GPU path:" >&2
  echo "  bash scripts/launch_hf_jobs.sh $base" >&2
  if [[ "$stage" == *-r4 ]]; then
    local cfg="grpo_env_qwen3_4b_det_r4.yaml"
    [[ "$base" == grpo-wc ]] && cfg="grpo_env_qwen3_4b_whitecircle_r4.yaml"
    echo "Round 4 trainer needs configs/$cfg and COMICLOC_REWARD_PROFILE=r4" >&2
    echo "  COMICLOC_WC_MAX_EVENTS_PER_SEC=4.5 COMICLOC_WC_MIN_VERDICT_COVERAGE=0.90 in its environment." >&2
  fi
  exit 2
}

plan() {
  echo "ComicLoc-Agent round 4 on Modal (${GPU}, base ${MODEL_BASE}); cap = function timeout, the most a stage can cost:"
  local total=0 row stage n
  # The chain: SFT, 3 merges (SFT + two GRPO adapters), 4 evals (base, SFT, det, WC), 1 private upload.
  for row in "sft-r4 1" "merge 3" "eval-r4 4" "upload-private 1"; do
    read -r stage n <<<"$row"
    print_estimate "modal" "$stage" "$GPU" "$RATE" "$CPU_RATE"
    echo "      x $n run(s): cap <= \$$(usd "$(mul "$LAST_CAP_COST" "$n")")"
    total="$(awk -v a="$total" -v b="$LAST_CAP_COST" -v n="$n" 'BEGIN { print a + b * n }')"
  done
  echo "  R4 Modal chain worst case: \$$(usd "$total")"
  echo "  GRPO (det + WC) is not a Modal stage; it runs on HF Jobs (bash scripts/launch_hf_jobs.sh plan)."
  modal_budget_guard "$total"
}

echo "== stage: $STAGE on Modal ($([[ $EXECUTE == 1 ]] && echo EXECUTE || echo dry run: nothing runs))"
case "$STAGE" in
  plan) plan; exit 0 ;;
  grpo-det|grpo-wc|grpo-det-r4|grpo-wc-r4) grpo_refusal "$STAGE" ;;
  sync-eval)
    CMD=(modal volume get --force comicloc-runs /eval_r4 "$SYNC_DIR")
    show_cmd "${CMD[@]}"
    if [[ "$EXECUTE" != 1 ]]; then echo "(dry run) add --execute to run; no cost (no GPU)"; exit 0; fi
    command -v modal >/dev/null || { echo "modal CLI not found: uv tool install modal && modal setup" >&2; exit 1; }
    mkdir -p "$SYNC_DIR"; "${CMD[@]}"; echo "reports: $SYNC_DIR/eval_r4"; exit 0 ;;
  sft|sft-r4) PLAN_STAGE="$STAGE" ;;
  merge)
    [[ -n "$ADAPTER" && -n "$DST" ]] || { echo "merge needs --adapter <dir> and --dst <dir> on the Volume" >&2; exit 2; }
    PLAN_STAGE=merge ;;
  eval) PLAN_STAGE=eval-r4 ;;
  upload-private)
    [[ -n "$EVAL_MODEL" && -n "$REPO_ID" ]] || {
      echo "upload-private needs --model /outputs/<merged dir> and --repo-id <ns>/<name>" >&2; exit 2; }
    PLAN_STAGE=upload-private ;;
  *) echo "unknown stage $STAGE (plan | sft-r4 | sft | merge | eval | sync-eval | upload-private)" >&2; exit 2 ;;
esac

print_estimate "modal" "$PLAN_STAGE" "$GPU" "$RATE" "$CPU_RATE"
modal_budget_guard "$LAST_CAP_COST"

RENDER_DIR="$(mktemp -d "${TMPDIR:-/tmp}/comicloc-configs.XXXXXX")"
trap 'rm -rf "$RENDER_DIR"' EXIT
render_configs "$RENDER_DIR"

CMD=(modal run "$REPO_ROOT/scripts/modal_app.py" --stage "$STAGE" --gpu "$GPU" --base-model "$MODEL_BASE")
case "$STAGE" in
  merge) CMD+=(--adapter "$ADAPTER" --dst "$DST") ;;
  eval) CMD+=(--model "${EVAL_MODEL:-$MODEL_BASE}" --namespace "${HF_NAMESPACE:-<HF_NAMESPACE>}" --seeds "$SEEDS")
        [[ -n "$TAG" ]] && CMD+=(--tag "$TAG") ;;
  upload-private) CMD+=(--model "$EVAL_MODEL" --repo-id "$REPO_ID"); [[ -n "$TAG" ]] && CMD+=(--tag "$TAG") ;;
esac
echo "  env: COMICLOC_MODAL_GPU=$GPU COMICLOC_BASE_MODEL=$MODEL_BASE COMICLOC_RENDERED_CONFIGS=<rendered configs/>"
show_cmd "${CMD[@]}"
[[ "$STAGE" == eval ]] && echo "  then: bash scripts/launch_modal.sh sync-eval --execute"
if [[ "$EXECUTE" != 1 ]]; then
  echo "(dry run) add --execute to run"
  exit 0
fi
command -v modal >/dev/null || { echo "modal CLI not found: uv tool install modal && modal setup" >&2; exit 1; }
case "$STAGE" in sft|sft-r4|eval) require_env HF_NAMESPACE ;; esac
COMICLOC_MODAL_GPU="$GPU" COMICLOC_BASE_MODEL="$MODEL_BASE" COMICLOC_RENDERED_CONFIGS="$RENDER_DIR" \
  MODAL_IMAGE_BUILDER_VERSION="${MODAL_IMAGE_BUILDER_VERSION:-2025.06}" "${CMD[@]}"
