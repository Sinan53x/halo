# Shared by scripts/launch_hf_jobs.sh and scripts/launch_modal.sh (sourced, not run).
# Stage plan, cost estimate, budget guard and config rendering. Prices are USD per GPU-hour list estimates as of
# 2026-12; override with the env vars below and check live prices (`hf jobs hardware`, https://modal.com/pricing).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_MODEL="Qwen/Qwen3-4B-Instruct-2507"
HALO_VERSION="1.3.0"

# Wall-clock caps (hours) are the job timeouts, so the cap cost is a hard upper bound; expected hours are planning
# figures (Halo's White Circle cookbook: Qwen3-4B, 1 trainer + 1 vLLM GPU, 200 steps of 32 completions = 55 min on
# B300; our multi-turn tool episodes at 150 steps are budgeted at ~2x that on H200).
#            stage      gpus  expected_h  cap_h
STAGE_PLAN=( "sft        1     0.75        1.5"
             "merge-sft  0     0.25        0.5"
             "eval       1     0.5         1.0"
             "grpo-det   2     2.0         3.0"
             "grpo-wc    2     2.5         3.5" )

stage_field() {  # stage_field <stage> <gpus|expected|cap>
  local want="$1" what="$2" row stage gpus expected cap
  for row in "${STAGE_PLAN[@]}"; do
    read -r stage gpus expected cap <<<"$row"
    if [[ "$stage" == "$want" ]]; then
      case "$what" in gpus) echo "$gpus" ;; expected) echo "$expected" ;; cap) echo "$cap" ;; esac
      return 0
    fi
  done
  echo "unknown stage $1" >&2
  return 1
}

usd() { awk -v a="$1" 'BEGIN { printf "%.2f", a }'; }
mul() { awk -v a="$1" -v b="$2" -v c="${3:-1}" 'BEGIN { printf "%.4f", a * b * c }'; }

# print_estimate <platform> <stage> <gpu label> <usd per gpu-hour> [cpu usd/h for gpu-less stages] [billed gpus]
print_estimate() {
  local platform="$1" stage="$2" gpu="$3" rate="$4" cpu_rate="${5:-0.10}" gpus="${6:-}"
  local expected cap exp_cost cap_cost
  [[ -z "$gpus" ]] && gpus="$(stage_field "$stage" gpus)"
  expected="$(stage_field "$stage" expected)"; cap="$(stage_field "$stage" cap)"
  if [[ "$gpus" == 0 ]]; then
    exp_cost="$(mul "$expected" "$cpu_rate")"; cap_cost="$(mul "$cap" "$cpu_rate")"
    printf '  %-9s %-14s CPU only          expected %4sh  ~$%-7s cap %4sh  <= $%s\n' \
      "$stage" "$platform" "$expected" "$(usd "$exp_cost")" "$cap" "$(usd "$cap_cost")"
  else
    exp_cost="$(mul "$gpus" "$expected" "$rate")"; cap_cost="$(mul "$gpus" "$cap" "$rate")"
    printf '  %-9s %-14s %sx %-8s @ $%s/GPU-h  expected %s GPU-h ~$%-7s cap %s GPU-h <= $%s\n' \
      "$stage" "$platform" "$gpus" "$gpu" "$rate" "$(usd "$(mul "$gpus" "$expected")")" "$(usd "$exp_cost")" \
      "$(usd "$(mul "$gpus" "$cap")")" "$(usd "$cap_cost")"
  fi
  LAST_CAP_COST="$cap_cost"
}

# budget_guard <cap cost of what is about to run>: refuse when spent + cap exceeds the budget.
budget_guard() {
  local cap_cost="$1" budget="${COMICLOC_BUDGET_USD:-150}" spent="${COMICLOC_SPENT_USD:-0}"
  local after
  after="$(awk -v s="$spent" -v c="$cap_cost" 'BEGIN { printf "%.2f", s + c }')"
  echo "  budget: spent \$$spent + this cap \$$(usd "$cap_cost") = \$$after of \$$budget (COMICLOC_SPENT_USD / COMICLOC_BUDGET_USD)"
  if awk -v a="$after" -v b="$budget" 'BEGIN { exit !(a > b) }'; then
    echo "REFUSED: the worst case would exceed the budget. Raise COMICLOC_BUDGET_USD only on purpose." >&2
    return 1
  fi
}

require_env() {  # require_env VAR... : fail on the first unset variable, naming .env.example
  local var
  for var in "$@"; do
    if [[ -z "${!var:-}" ]]; then
      echo "Missing \$$var (see .env.example; export it or put it in an untracked .env)." >&2
      return 1
    fi
  done
}

# render_configs <dir>: copy configs/ with HF_NAMESPACE and WHITECIRCLE_ENV_ID filled in (`dataset` and reward terms
# cannot be overridden on the command line). Identifiers only; secrets are never written to disk.
render_configs() {
  local out="$1" ns="${HF_NAMESPACE:-<HF_NAMESPACE>}" env_id="${WHITECIRCLE_ENV_ID:-<WHITECIRCLE_ENV_ID>}"
  local policy_id="${WHITECIRCLE_POLICY_ID:-<WHITECIRCLE_POLICY_ID>}"
  mkdir -p "$out"
  local f
  for f in "$REPO_ROOT"/configs/*.yaml; do
    sed -e "s|HF_NAMESPACE/|${ns}/|g" -e "s|environment_id: WHITECIRCLE_ENV_ID|environment_id: ${env_id}|" \
      -e "s|policies: \[WHITECIRCLE_POLICY_ID\]|policies: [${policy_id}]|" \
      "$f" > "$out/$(basename "$f")"
  done
}

load_dotenv() {  # export KEY=VALUE lines of an untracked .env, if present, without echoing them. An explicitly
  # exported variable wins over the .env value (usual dotenv precedence).
  [[ -f "$REPO_ROOT/.env" ]] || return 0
  local key saved=()
  while IFS='=' read -r key _ || [[ -n "$key" ]]; do
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    [[ -n "${!key+x}" ]] && saved+=("$key=${!key}")
  done < "$REPO_ROOT/.env"
  set -a
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.env"
  set +a
  ((${#saved[@]})) && export "${saved[@]}"
  return 0
}


# parse_hf_job_id <output of hf jobs run>: print the 24-hex job id. huggingface_hub 1.8 prints
# `Job started with ID: <id>` in every mode; 2.x prints `id=<id> ...` in agent mode and `  id: <id>` in human mode.
parse_hf_job_id() {
  local line
  while IFS= read -r line || [[ -n "$line" ]]; do
    if [[ "$line" =~ ^id=([0-9a-f]{24})([[:space:]]|$) ]]; then
      printf '%s\n' "${BASH_REMATCH[1]}"
      return 0
    fi
    if [[ "$line" =~ ^Job[[:space:]]started[[:space:]]with[[:space:]]ID:[[:space:]]([0-9a-f]{24})([[:space:]]|$) ]]; then
      printf '%s\n' "${BASH_REMATCH[1]}"
      return 0
    fi
    if [[ "$line" =~ ^[[:space:]]*id:[[:space:]]([0-9a-f]{24})([[:space:]]|$) ]]; then
      printf '%s\n' "${BASH_REMATCH[1]}"
      return 0
    fi
  done
  return 1
}

show_cmd() {  # print a command array, one shell-quoted word at a time
  printf '    '
  printf '%q ' "$@"
  printf '\n'
}
