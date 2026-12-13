#!/usr/bin/env bash
# ComicLoc-Agent training on Hugging Face Jobs (Halo 1.3.0 images), paid from the HF compute credits.
#
#   bash scripts/launch_hf_jobs.sh <stage> [--execute] [--hardware FLAVOR] [--init-from base|sft]
#   stages: sft | merge-sft | grpo-det | grpo-wc | eval | policies | plan
#   flavors: rtx-pro-6000 ($2.75/h, default) | rtx-pro-6000x2 ($5.50/h) | h200 ($5.00/h) | h200x2 ($10.00/h)
#   (verified against `hf jobs hardware` on 2026-12-06; `rtx` is an alias of `rtx-pro-6000`)
#
# Dry run by default: prints the cost estimate, the budget check and the exact `hf jobs run` commands, and submits
# nothing. --execute submits (`--detach`).
#
# GRPO runs as two single-GPU jobs in one network group, Halo's official recipe
# (human-docs/huggingface-jobs.md "Online GRPO in a network group"): a vLLM rollout server and the trainer, each
# with the same timeout. A single-container 2-GPU job is NOT possible on HF Jobs: one job runs one image, the
# NCCL-patched vLLM server exists only in halo:vllm-0.32.0-1.3.0, the trainer only in the halo training image
# (which ships no vllm at all), and the trainer refuses an unpatched server via /server_info. Cost is identical
# anyway: 2 x rtx-pro-6000 = $5.50/h = rtx-pro-6000x2. The x2 flavors are for stages that scale inside ONE job:
# sft uses both GPUs (--nproc 2). Cancel the vLLM server when the trainer ends: `hf jobs cancel <vllm job id>`.
#
# eval runs `python3 -m comicloc.eval.run_eval` on the vLLM image (its engine): the base eval is
# `bash scripts/launch_hf_jobs.sh eval --execute`; trained evals pass --model and reuse the persisted base report.
#
# Order for the trained-artifact chain: sft, merge-sft, then either GRPO arm with `--init-from sft`. Both GRPO arms
# read the same immutable merged checkpoint at /outputs/comicloc-sft-merged. `--init-from base` is the explicit
# no-SFT ablation; every other value is rejected rather than falling back to base.
#
# Needs: huggingface_hub>=1.8.0 (`hf`), `hf auth login` with job.write, a private bucket
# (`hf buckets create comicloc-runs --private`), HF_NAMESPACE, and for grpo-wc WHITECIRCLE_API_KEY, WHITECIRCLE_ENV_ID
# and WHITECIRCLE_POLICY_ID (printed by the `policies` stage, which runs scripts/provision_whitecircle_policy.py).
# Secrets reach the job through `--secrets NAME` (read from your environment), never through the command line.
# Checkpoints stay in the private bucket; nothing is pushed to the Hub.
#
# Budget guard: COMICLOC_BUDGET_USD (default 150, the claimed HF credits) and COMICLOC_SPENT_USD (default 0). A stage
# is refused when spent + its worst case (GPUs x timeout x rate) exceeds the budget.
# Rates (USD per GPU-hour, override): HF_RTX6000_USD (2.75, HF Jobs list price), HF_H200_USD (5.00, the h200 list
# price; x2/x4/x8 multiply linearly), HF_CPU_USD (0.03, cpu-upgrade).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_launch_common.sh"

STAGE="${1:-plan}"; shift || true
EXECUTE=0; HARDWARE="rtx-pro-6000"; INIT_FROM="base"
EVAL_MODEL=""; EVAL_FILE=""; EVAL_SEEDS=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --execute) EXECUTE=1; shift ;;
    --hardware) HARDWARE="$2"; shift 2 ;;
    --init-from) INIT_FROM="$2"; shift 2 ;;
    --model) EVAL_MODEL="$2"; shift 2 ;;
    --eval-file) EVAL_FILE="$2"; shift 2 ;;
    --seeds) EVAL_SEEDS="$2"; shift 2 ;;
    -h|--help) sed -n '2,31p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown argument $1 (see --help)" >&2; exit 2 ;;
  esac
done

case "$INIT_FROM" in
  base|sft) ;;
  *) echo "--init-from must be exactly 'base' or 'sft' (got '$INIT_FROM'); refusing to fall back to the base model" >&2
     exit 2 ;;
esac

load_dotenv
NS="${HF_NAMESPACE:-<HF_NAMESPACE>}"
BUCKET="hf://buckets/${NS}/comicloc-runs"
# --hardware names a live `hf jobs hardware` flavor verbatim. FLAVOR_GPUS is how many accelerators one job of that
# flavor bills; RATE stays per GPU-hour so xN flavors cost N times the single-GPU rate.
case "$HARDWARE" in
  h200)              FLAVOR="h200";           FLAVOR_GPUS=1 ;;
  h200x2)            FLAVOR="h200x2";         FLAVOR_GPUS=2 ;;
  rtx|rtx-pro-6000)  FLAVOR="rtx-pro-6000";   FLAVOR_GPUS=1 ;;
  rtx-pro-6000x2)    FLAVOR="rtx-pro-6000x2"; FLAVOR_GPUS=2 ;;
  *) echo "--hardware must be rtx-pro-6000, rtx-pro-6000x2, h200 or h200x2 (got '$HARDWARE'; see hf jobs hardware)" >&2
     exit 2 ;;
esac
case "$FLAVOR" in
  h200*)        IMAGE_FAMILY="hopper";    RATE="${HF_H200_USD:-5.00}";    GPU_LABEL="H200";       ATTN=() ;;
  rtx-pro-6000*) IMAGE_FAMILY="blackwell"; RATE="${HF_RTX6000_USD:-2.75}"; GPU_LABEL="RTX6000PRO"
                ATTN=(--attn_implementation=sdpa) ;;  # FA4 does not run on the RTX PRO 6000 (huggingface-jobs.md)
esac
IMAGE="public.ecr.aws/whitecircle/halo:${IMAGE_FAMILY}-${HALO_VERSION}"
VLLM_IMAGE="public.ecr.aws/whitecircle/halo:vllm-0.32.0-${HALO_VERSION}"
EVAL_MODEL="${EVAL_MODEL:-$BASE_MODEL}"
EVAL_FILE="${EVAL_FILE:-hf://datasets/${NS}/comicloc-scenes/eval.jsonl}"
EVAL_SEEDS="${EVAL_SEEDS:-42,43,44}"

if [[ "$INIT_FROM" == "sft" ]]; then
  POLICY_MODEL="/outputs/comicloc-sft-merged"   # written by the merge-sft stage
else
  POLICY_MODEL="$BASE_MODEL"
fi

RENDER_DIR="$(mktemp -d "${TMPDIR:-/tmp}/comicloc-configs.XXXXXX")"
trap 'rm -rf "$RENDER_DIR"' EXIT
render_configs "$RENDER_DIR"

hours() { awk -v h="$(stage_field "$1" cap)" 'BEGIN { printf "%dm", h * 60 }'; }

run_or_show() {
  show_cmd "$@"
  if [[ "$EXECUTE" == 1 ]]; then "$@"; fi
}

# submit_job <hf jobs run args...>: print the command, submit it, print its output, and leave the 24-hex job id in
# SUBMITTED_JOB_ID. The output shape changed between huggingface_hub 1.8 and 2.x; parse_hf_job_id accepts both.
submit_job() {
  show_cmd "$@"
  SUBMITTED_JOB_ID=""
  if [[ "$EXECUTE" != 1 ]]; then
    return 0
  fi
  local output rc=0 id
  if output=$("$@" 2>&1); then
    rc=0
  else
    rc=$?
  fi
  printf '%s\n' "$output"
  if [[ "$rc" != 0 ]]; then
    return "$rc"
  fi
  if ! id="$(printf '%s\n' "$output" | parse_hf_job_id)"; then
    echo "hf jobs run succeeded but printed no parseable 24-hex job id; inspect the output above before continuing" >&2
    return 1
  fi
  SUBMITTED_JOB_ID="$id"
  echo "    job id: $SUBMITTED_JOB_ID"
}

common_env=(-e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/outputs/hf -e HALO_IN_CONTAINER=1 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1)

stage_gpus() {  # stage_gpus <stage>: billed GPUs. sft scales with the flavor (--nproc N); the rest are fixed.
  case "$1" in
    sft) echo "$FLAVOR_GPUS" ;;
    *) stage_field "$1" gpus ;;
  esac
}

plan() {
  echo "ComicLoc-Agent on HF Jobs (${GPU_LABEL}, flavor ${FLAVOR}); cap = timeout, the most a stage can cost:"
  local s total=0
  for s in sft merge-sft eval grpo-det grpo-wc; do
    print_estimate "hf-jobs" "$s" "$GPU_LABEL" "$RATE" "${HF_CPU_USD:-0.03}" "$(stage_gpus "$s")"
    total="$(awk -v a="$total" -v b="$LAST_CAP_COST" 'BEGIN { print a + b }')"
  done
  echo "  all five stages, worst case: \$$(usd "$total")"
  echo "  grpo-* bill two single-GPU jobs; x2 flavors apply to sft only"
  echo "  live prices: hf jobs hardware"
}

stage_sft() {
  local cmd=(hf jobs run --detach --name comicloc-sft --flavor "$FLAVOR" --timeout "$(hours sft)"
    --secrets HF_TOKEN "${common_env[@]}"
    -v "$RENDER_DIR:/configs:ro" -v "$BUCKET:/outputs"
    "$IMAGE" --
    uvx "whitehalo==${HALO_VERSION}" launch sft /configs/sft_qwen3_4b_lora.yaml --nproc "$FLAVOR_GPUS" --
    --output_dir=/outputs/comicloc-sft --report_to=none ${ATTN[@]+"${ATTN[@]}"})
  run_or_show "${cmd[@]}"
}

stage_merge_sft() {
  # Halo writes epoch checkpoints as checkpoint-<step>; prefer a root adapter if a future run writes one. The
  # streaming merge folds shards one at a time so the CPU flavor never holds the whole 4B model in memory.
  local inner='adapter_dir=/outputs/comicloc-sft; '
  inner+='if [ ! -f "$adapter_dir/adapter_config.json" ]; then '
  inner+='adapter_dir=$(ls -d /outputs/comicloc-sft/checkpoint-* 2>/dev/null | sort -t- -k2,2n | tail -n 1); fi; '
  inner+='if [ -z "$adapter_dir" ] || [ ! -f "$adapter_dir/adapter_config.json" ]; then '
  inner+='echo "no PEFT adapter found under /outputs/comicloc-sft" >&2; exit 1; fi; '
  inner+='echo "merging adapter: $adapter_dir"; '
  inner+='halo run merge-peft-adapters --adapter_dir "$adapter_dir" --output_dir /outputs/comicloc-sft-merged --streaming'
  local cmd=(hf jobs run --detach --name comicloc-merge-sft --flavor cpu-upgrade --timeout "$(hours merge-sft)"
    --secrets HF_TOKEN -e HF_HOME=/outputs/hf -v "$BUCKET:/outputs"
    "$IMAGE" -- bash -lc "$inner")
  run_or_show "${cmd[@]}"
}

stage_grpo() {  # stage_grpo <det|wc>
  local kind="$1" stage="grpo-$1" config="grpo_env_qwen3_4b_det.yaml" group="comicloc-grpo-$1"
  local wc_secrets=()
  if [[ "$kind" == wc ]]; then
    config="grpo_env_qwen3_4b_whitecircle.yaml"; wc_secrets=(--secrets WHITECIRCLE_API_KEY)
  fi
  local model_mount=()
  [[ "$INIT_FROM" == sft ]] && model_mount=(-v "$BUCKET:/outputs:ro")
  local server=(hf jobs run --detach --name "${group}-vllm" --flavor "$FLAVOR" --timeout "$(hours "$stage")"
    --network-group "$group" --network-alias vllm -e VLLM_SERVER_DEV_MODE=1 --secrets HF_TOKEN
    ${model_mount[@]+"${model_mount[@]}"}
    "$VLLM_IMAGE" --
    vllm serve "$POLICY_MODEL" --port 8000 --dtype auto --gpu-memory-utilization 0.85
    --weight-transfer-config '{"backend":"nccl"}' --return-tokens-as-token-ids
    --logprobs-mode processed_logprobs --enable-prefix-caching
    --enable-auto-tool-choice --tool-call-parser hermes)
  local inner="python3 -c 'import scripts.train_comicloc_env_grpo' && "
  inner+="torchrun --nproc_per_node=1 /comicloc/scripts/train_comicloc_env_grpo.py /comicloc/configs/${config}"
  inner+=" --model_name_or_path=${POLICY_MODEL} --rollout_server_url=http://\${HF_NETWORK_GROUP_PREFIX}vllm:8000"
  inner+=" --rollout_connection_timeout=900 --output_dir=/outputs/comicloc-${stage} --report_to=none ${ATTN[*]:-}"
  local trainer=(hf jobs run --detach --name "${group}-trainer" --flavor "$FLAVOR" --timeout "$(hours "$stage")"
    --network-group "$group" --secrets HF_TOKEN ${wc_secrets[@]+"${wc_secrets[@]}"} "${common_env[@]}"
    -e PYTHONPATH=/comicloc:/workspace -e HALO_ROOT=/workspace
    -e "COMICLOC_WC_MAX_EVENTS_PER_SEC=${COMICLOC_WC_MAX_EVENTS_PER_SEC:-4.5}"
    -e "COMICLOC_WC_MIN_VERDICT_COVERAGE=${COMICLOC_WC_MIN_VERDICT_COVERAGE:-0.90}"
    -v "$REPO_ROOT/comicloc:/comicloc/comicloc:ro" -v "$REPO_ROOT/scripts:/comicloc/scripts:ro"
    -v "$RENDER_DIR:/comicloc/configs:ro" -v "$BUCKET:/outputs"
    "$IMAGE" -- bash -lc "$inner")
  echo "  1) rollout server (submitted first):"
  if ! submit_job "${server[@]}"; then
    echo "rollout server submission failed; no trainer is launched" >&2
    return 1
  fi
  local server_id="$SUBMITTED_JOB_ID" trainer_id=""
  if [[ "$EXECUTE" != 1 ]]; then
    server_id="<vllm job id>"
  fi
  echo "  2) trainer (waits for the server through Halo's connection timeout):"
  if ! submit_job "${trainer[@]}"; then
    echo "TRAINER LAUNCH FAILED. Cancelling the paid rollout server now:" >&2
    echo "  hf jobs cancel $server_id" >&2
    if [[ "$EXECUTE" == 1 ]]; then
      hf jobs cancel "$server_id" || {
        echo "automatic cancellation failed; run exactly: hf jobs cancel $server_id" >&2
        return 1
      }
    fi
    return 1
  fi
  trainer_id="$SUBMITTED_JOB_ID"
  [[ "$EXECUTE" == 1 ]] || trainer_id="<trainer job id>"
  echo "  rollout server job: $server_id"
  echo "  trainer job:        $trainer_id"
  echo "  then: hf jobs logs $trainer_id"
  echo "  when the trainer exits, stop the paid server: hf jobs cancel $server_id"
}

stage_eval() {
  # One job on the vLLM image: run_eval's `hf` backend auto-picks the `vllm` engine on CUDA. A trained-model eval
  # reuses the persisted /outputs/eval/base.json for the Base-vs-Trained table; a fresh: or hf:// eval file keeps
  # the run keyless. The comicloc tree mounts at /comicloc/comicloc with PYTHONPATH=/comicloc.
  local out="/outputs/eval/base.json" name="comicloc-eval"
  if [[ "$EVAL_MODEL" != "$BASE_MODEL" ]]; then
    out="/outputs/eval/$(basename "$EVAL_MODEL").json"; name="comicloc-eval-$(basename "$EVAL_MODEL" | tr '/:' '-')"
  fi
  local inner='set -e; mkdir -p /outputs/eval; EXTRA=(); '
  inner+='if [ "$COMICLOC_EVAL_MODEL" != "$COMICLOC_BASE_MODEL" ] && [ -f /outputs/eval/base.json ]; then '
  inner+='EXTRA=(--compare-base /outputs/eval/base.json); fi; '
  inner+='python3 -m comicloc.eval.run_eval --model "$COMICLOC_EVAL_MODEL" --eval-file "$COMICLOC_EVAL_FILE" '
  inner+='--seeds "$COMICLOC_EVAL_SEEDS" --output '"$out"' "${EXTRA[@]}"'
  local cmd=(hf jobs run --detach --name "$name" --flavor "$FLAVOR" --timeout "$(hours eval)"
    --secrets HF_TOKEN -e HF_HOME=/outputs/hf -e PYTHONPATH=/comicloc
    -e "COMICLOC_EVAL_MODEL=$EVAL_MODEL" -e "COMICLOC_BASE_MODEL=$BASE_MODEL"
    -e "COMICLOC_EVAL_FILE=$EVAL_FILE" -e "COMICLOC_EVAL_SEEDS=$EVAL_SEEDS"
    -v "$REPO_ROOT/comicloc:/comicloc/comicloc:ro" -v "$BUCKET:/outputs"
    "$VLLM_IMAGE" -- bash -lc "$inner")
  run_or_show "${cmd[@]}"
}

stage_policies() {
  # Runs ComicLoc's selector-preserving provisioner. Stock Halo create-whitecircle-policies is not used because it
  # hardcodes applies_to="output" and drops event_selector_list, skipping tool-call arguments.
  local inner="python3 /comicloc/scripts/provision_whitecircle_policy.py --config /comicloc/configs/whitecircle_policy.yaml"
  [[ "$EXECUTE" == 1 ]] && inner+=" --execute"
  local cmd=(hf jobs run --detach --name comicloc-wc-policies --flavor cpu-basic --timeout 15m
    --secrets WHITECIRCLE_API_KEY --secrets WHITECIRCLE_ENV_ID
    -v "$REPO_ROOT/scripts:/comicloc/scripts:ro" -v "$RENDER_DIR:/comicloc/configs:ro"
    "$IMAGE" -- bash -lc "$inner")
  submit_job "${cmd[@]}"
  return 0
}

echo "== stage: $STAGE  ($([[ $EXECUTE == 1 ]] && echo EXECUTE || echo dry run: nothing is submitted))"
case "$STAGE" in
  plan) plan; exit 0 ;;
  policies)
    [[ "$EXECUTE" == 1 ]] && require_env WHITECIRCLE_API_KEY WHITECIRCLE_ENV_ID
    stage_policies; exit 0 ;;
  eval|grpo-det|grpo-wc)
    if [[ "$FLAVOR_GPUS" != 1 ]]; then
      if [[ "$STAGE" == eval ]]; then
        echo "eval runs one engine on one GPU; --hardware $HARDWARE is a ${FLAVOR_GPUS}-GPU job and would bill an" >&2
        echo "idle GPU. Use --hardware rtx-pro-6000 or h200." >&2
      else
        echo "$STAGE runs as TWO single-GPU jobs in a network group: HF Jobs runs one image per job, and Halo's" >&2
        echo "patched vLLM server and its trainer ship in different images. 2 x rtx-pro-6000 already costs the" >&2
        echo "same as rtx-pro-6000x2 (\$5.50/h). Use --hardware rtx-pro-6000 or h200." >&2
      fi
      exit 2
    fi ;;
  sft|merge-sft) ;;
  *) echo "unknown stage $STAGE (sft | merge-sft | eval | grpo-det | grpo-wc | policies | plan)" >&2; exit 2 ;;
esac

print_estimate "hf-jobs" "$STAGE" "$GPU_LABEL" "$RATE" "${HF_CPU_USD:-0.03}" "$(stage_gpus "$STAGE")"
budget_guard "$LAST_CAP_COST"
if [[ "$EXECUTE" == 1 ]]; then
  command -v hf >/dev/null || { echo "hf CLI not found: pip install -U 'huggingface_hub>=1.8.0'" >&2; exit 1; }
  require_env HF_NAMESPACE HF_TOKEN
  [[ "$STAGE" == grpo-wc ]] && require_env WHITECIRCLE_API_KEY WHITECIRCLE_ENV_ID WHITECIRCLE_POLICY_ID
  render_configs "$RENDER_DIR"
fi

case "$STAGE" in
  sft) stage_sft ;;
  merge-sft) stage_merge_sft ;;
  eval) stage_eval ;;
  grpo-det) stage_grpo det ;;
  grpo-wc) stage_grpo wc ;;
esac
[[ "$EXECUTE" == 1 ]] || echo "(dry run) add --execute to submit"
