#!/usr/bin/env bash
# Recipe driver for the judged R4 checkpoint (Sinanxv/comicloc-qwen3-4b-r4-champion). Read docs/REPRODUCE.md first.
#
#   bash scripts/reproduce_r4.sh [STAGE] [--execute] [stage options]
#
#   plan          (default) print every stage's command in order, with unresolved inputs marked
#   verify        local, read-only, free: frozen benchmark hashes, config record vs code, pinned revisions,
#                 hashes of local evidence caches if present, recorded R4 per-seed scores
#   rebuild-data  local, offline, free: rebuild train_scenes.jsonl and both DPO pair sets from the rollout and
#                 White Circle verdict caches; compare byte hashes with the recorded files
#   stage-inputs  download the pinned Hub datasets (and optionally the R2 init) and copy them to the Modal Volume
#   r2            print the reconstructed R2 SFT + environmental GRPO commands (HF Jobs, two GPUs); never executes
#   sft           R4 distilled SFT (Halo SFT, Modal H200) through scripts/launch_modal.sh sft-r4
#   restem        R4 White Circle ReST-EM refinement (Halo SFT via whitehalo, Modal H200)
#   dpo1 | dpo2   R4 DPO iterations (TRL DPOTrainer inside the Halo image, Modal H200)
#   merge         --adapter <Volume dir> --dst <Volume dir>: forwards to scripts/launch_modal.sh merge
#   soup          50/50 bf16 weight average of the two merged DPO checkpoints (Modal CPU)
#   eval          keyless 3-benchmark eval of the soup, seeds 42,43,44 (Modal H200, vLLM image)
#   compare       --report <eval.json>: per-seed comparison with eval_results_r4/r4_soup_dpo_i1_i2/eval.json
#
# Dry run by default: nothing runs, nothing is downloaded or billed. --execute runs exactly ONE stage, and refuses
# when its command still holds an <UNRESOLVED:...> input. Set those through the environment variables below.
#
#   HF_NAMESPACE           dataset/model owner (default Sinanxv)
#   COMICLOC_REPRO_DIR     local staging dir, outside the repo (default ${TMPDIR:-/tmp}/comicloc-r4-repro)
#   COMICLOC_REPRO_PREFIX  fresh directory on the Modal Volume for every output (default r4_repro)
#   COMICLOC_EVIDENCE_DIR  rollout + verdict caches for rebuild-data (default ~/.cache/comicloc/rest_em)
#   R2_INIT                DPO iter-1 init (default Sinanxv/comicloc-qwen3-4b); R2_INIT_REVISION pins and stages it
#   R4_DPO_LR              DPO learning rate: 1.5e-5 in both saved training_args.bin files
#   R4_RESTEM_INIT         ReST-EM init model: R2 champion
#   R4_DPO2_INIT           DPO iter-2 init (a merged WC ReST-EM checkpoint; epoch 2)
#   R4_DPO2_EPOCHS         DPO iter-2 epochs (default 2, select checkpoint 83 after epoch 1)
#   COMICLOC_MODAL_BUDGET_USD / COMICLOC_MODAL_SPENT_USD   budget guard, as in scripts/launch_modal.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_launch_common.sh"

STAGE="${1:-plan}"; shift || true
[[ "$STAGE" == -h || "$STAGE" == --help ]] && { sed -n '2,36p' "${BASH_SOURCE[0]}"; exit 0; }
EXECUTE=0; FWD=(); REPORT=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --execute) EXECUTE=1; shift ;;
    --report) REPORT="$2"; shift 2 ;;
    --adapter|--dst) FWD+=("$1" "$2"); shift 2 ;;
    -h|--help) sed -n '2,36p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown argument $1 (see --help)" >&2; exit 2 ;;
  esac
done

load_dotenv
PY="${PYTHON:-python3}"
NS="${HF_NAMESPACE:-Sinanxv}"
DIR="${COMICLOC_REPRO_DIR:-${TMPDIR:-/tmp}/comicloc-r4-repro}"
PREFIX="${COMICLOC_REPRO_PREFIX:-r4_repro}"
EVIDENCE="${COMICLOC_EVIDENCE_DIR:-$HOME/.cache/comicloc/rest_em}"
WC_POLICY_V2="8172f538-6a62-40fb-8602-ed9e4aceea8b"   # public policy id (model card); verdict-cache keys include it
VOLUME="comicloc-runs"   # hard-coded in scripts/modal_app.py and scripts/modal_rest_em.py (created if missing)
V="/outputs/$PREFIX"
R2_INIT_REVISION="${R2_INIT_REVISION:-3030ba075e4d7178bc7f04c33e6f255cc88b7d86}"
R2_INIT="${R2_INIT:-$NS/comicloc-qwen3-4b}"
[[ -n "${R2_INIT_REVISION:-}" ]] && R2_INIT="$V/models/comicloc-qwen3-4b"
DPO_LR="${R4_DPO_LR:-1.5e-5}"
RESTEM_INIT="${R4_RESTEM_INIT:-$R2_INIT}"
DPO2_INIT="${R4_DPO2_INIT:-$V/comicloc-r4-rest-em-wc-ep2-merged}"
DPO2_EPOCHS="${R4_DPO2_EPOCHS:-2}"

case "$(mkdir -p "$DIR" 2>/dev/null; cd "$DIR" 2>/dev/null && pwd -P)" in
  "$(cd "$REPO_ROOT" && pwd -P)"|"$(cd "$REPO_ROOT" && pwd -P)"/*)
    echo "COMICLOC_REPRO_DIR must be outside the repository" >&2; exit 2 ;;
esac

# Pinned Hub inputs: name, revision (from data/built-r4/*_manifest.json), staged form (raw snapshot or save_to_disk).
DATASETS=( "comicloc-dpo-v4-wc        73f67fc5f563a33f6b411d70143259fa3fa9ef74 raw"
           "comicloc-dpo-v4-iter2-wc  ff04d6ec8e1ea6ecc8bb06a17896f58685a3c617 raw"
           "comicloc-rest-em-v4-wc    e855d3d54a61ef127f06b64177c5a61a1640c376 disk"
           "comicloc-sft-v4           557561770f30ccce31edba1e48bcc8a372a7cf45 raw" )
# Recorded sha256 of the local evidence (rollouts summary, DPO manifests, and this driver's rebuild probe).
EVIDENCE_SHA=( "train_scenes.jsonl                01f04f944ff9671381dc49a085cdd7ca30035feaa43966902fea5a6580871dc4"
               "r2_wc40/rollouts.jsonl            8dfa64fee27a05e0be6da0c452c62a28fe1ef0fec343d68e727de6cf1d80c1a1"
               "r4_sft_ep1/rollouts.jsonl         5dc95d8e86f083436a4db5ec60d43f7c981e216df4437ce759fab85f388db796"
               "r4_dpo_wc_ep2/rollouts.jsonl      7579a4d0b88e1f8e24edae9f70646aaa769b290c8271b22f1a8c73de0ce85bec"
               "pooled_r4_pure/wc_cache.jsonl     00523f6329f34177b9e5c68ede301d86ff2c6a40ea85a9353b6198704522a5b4"
               "dpo_wc_r4/dataset_dpo/train.jsonl        567563ad921d8450d7d61634bc530ace890bbc691886685cce8acda1272751bc"
               "dpo_wc_r4/dataset_dpo/test.jsonl         a0a2e124ac199c5745acb5484b0481918a236ce63a88cf5722075dd1eb2d6a3a"
               "dpo_wc_iter2_r4/dataset_dpo/train.jsonl  a9b8f9cef311d981e0ea40639aab9dbbed53945c66575abc53ede5a694c38676"
               "dpo_wc_iter2_r4/dataset_dpo/test.jsonl   6f1a17af9326bda2ed5f5893861d4bf2504afac60f55719f885fcb7aab9782ac" )

sha256() { shasum -a 256 "$1" 2>/dev/null | cut -d' ' -f1 || sha256sum "$1" | cut -d' ' -f1; }
ds_path() { [[ "$2" == disk ]] && echo "$V/datasets/$1.disk" || echo "$V/datasets/$1"; }

# run_cmd <cost-usd-cap|0> <cmd...>: print; with --execute, refuse unresolved inputs, guard the budget, run.
run_cmd() {
  local cap="$1"; shift
  show_cmd "$@"
  [[ "$EXECUTE" == 1 ]] || return 0
  local w
  for w in "$@"; do
    [[ "$w" == *"<UNRESOLVED:"* ]] && { echo "REFUSED: unresolved input in '$w'. Set it in the environment (see docs/REPRODUCE.md)." >&2; exit 2; }
  done
  if [[ "$cap" != 0 ]]; then
    COMICLOC_BUDGET_USD="${COMICLOC_MODAL_BUDGET_USD:-200}" COMICLOC_SPENT_USD="${COMICLOC_MODAL_SPENT_USD:-0}" \
      budget_guard "$cap" || exit 1
  fi
  "$@"
}

modal_rest_em() {  # modal_rest_em <cap usd> <args...>: one scripts/modal_rest_em.py stage on one H200 (or CPU)
  local cap="$1"; shift
  [[ "$EXECUTE" == 1 ]] && { command -v modal >/dev/null || { echo "modal CLI not found" >&2; exit 1; }; }
  run_cmd "$cap" env COMICLOC_MODAL_GPU=H200 MODAL_IMAGE_BUILDER_VERSION="${MODAL_IMAGE_BUILDER_VERSION:-2025.06}" \
    modal run "$REPO_ROOT/scripts/modal_rest_em.py" "$@"
}
GPU_CAP="$(mul 1.5 "${MODAL_H200_USD:-4.54}")"   # modal_rest_em.py GPU functions time out at 5400 s
CPU_CAP="$(mul 0.5 "${MODAL_CPU_USD:-0.50}")"     # soup_models times out at 1800 s

stage_verify() {
  local fail=0 row name want got rev
  echo "-- frozen benchmarks (canonical hashes f3249dc8 / 53b4ab08)"
  if (cd "$REPO_ROOT" && "$PY" -c 'import sys; sys.path.insert(0, "."); from comicloc.pipeline.rest_em import verify_frozen_benchmarks as v; p = v(); print("   ok:", {k: len(x) for k, x in p.items()})') 2>/dev/null; then :
  else echo "   FAIL or not importable with $PY (frozen files under data/built/comicloc-scenes)"; fail=1; fi
  echo "-- configs/dpo_qwen3_4b_wc_r4.yaml vs scripts/modal_rest_em.py::train_dpo"
  "$PY" - "$REPO_ROOT" <<'EOF' || fail=1
import re, sys
from pathlib import Path
root = Path(sys.argv[1])
rec = (root / "configs/dpo_qwen3_4b_wc_r4.yaml").read_text().splitlines()
src = (root / "scripts/modal_rest_em.py").read_text()
body = src[src.index("def train_dpo"):src.index("def soup_models")]
calls = body[body.index("peft_cfg = LoraConfig("):body.index("dpo_args = DPOConfig(")]  # LoraConfig + dpo_kwargs
block, want = None, {}
for line in rec:
    if re.match(r"^\S", line):
        block = line.split(":")[0]
    m = re.match(r"^  (\w+): ([^#\s][^#]*?)\s*(#.*)?$", line)
    if m and block in ("trl_dpo_config", "peft_lora"):
        want[(block, m.group(1))] = m.group(2)
def norm(v):
    v = v.split(" if ")[0].strip().strip('"')
    return {"true": "True", "false": "False"}.get(v, v)
def resolve(v):  # a bare parameter name (beta=beta) resolves to the train_dpo signature default
    m = re.search(rf"\b{v}: \w+ = ([^,\n)]+)", body) if re.fullmatch(r"[a-z_]\w*", v) else None
    return norm(m.group(1)) if m else v
bad = []
for (block, key), val in want.items():
    if key in ("target_modules", "reference_model", "r", "lora_alpha"):
        continue
    m = re.search(rf"\b{key}=([^,\n]+)", calls)
    got = resolve(norm(m.group(1))) if m else None
    if got != norm(val):
        bad.append(f"{block}.{key}: record {val!r}, code {got!r}")
if "lora_alpha=lora_r * 2" not in body or "lora_r: int = 64" not in body or "ref_model = None" not in body:
    bad.append("peft_lora: lora_r default 64 / lora_alpha = 2r / ref_model None no longer in train_dpo")
if "lr: float = 2.5e-5" not in src:
    bad.append("main() --lr default changed; update learning_rate_if_flag_omitted")
print("   ok: %d fixed settings match" % len(want) if not bad else "   MISMATCH:\n     " + "\n     ".join(bad))
sys.exit(1 if bad else 0)
EOF
  echo "-- pinned dataset revisions vs data/built-r4 manifests"
  for row in "${DATASETS[@]}"; do
    read -r name rev _ <<<"$row"
    if grep -rqs "$rev" "$REPO_ROOT"/data/built-r4/*.json; then echo "   ok: $name @ ${rev:0:12}"
    else echo "   MISSING: $name @ ${rev:0:12} not in data/built-r4"; fail=1; fi
  done
  echo "-- local evidence caches in $EVIDENCE (optional; unpublished)"
  for row in "${EVIDENCE_SHA[@]}"; do
    read -r name want <<<"$row"
    if [[ ! -f "$EVIDENCE/$name" ]]; then echo "   absent: $name"; continue; fi
    got="$(sha256 "$EVIDENCE/$name")"
    if [[ "$got" == "$want" ]]; then echo "   ok: $name"; else echo "   MISMATCH: $name ${got:0:16} != ${want:0:16}"; fail=1; fi
  done
  echo "-- recorded R4 soup held-out scores (eval_results_r4/r4_soup_dpo_i1_i2/eval.json)"
  "$PY" -c 'import json,sys; r=json.load(open(sys.argv[1])); print("   model", r["model"], "| sha", r["eval_sha256"][:8], "| per seed", {s: round(v["comicloc_score"], 4) for s, v in r["per_seed"].items()}, "| mean %.4f std %.4f" % (r["primary_mean"], r["primary_std"]))' \
    "$REPO_ROOT/eval_results_r4/r4_soup_dpo_i1_i2/eval.json" || fail=1
  [[ "$fail" == 0 ]] && echo "verify: all checks passed" || { echo "verify: FAILED" >&2; return 1; }
}

stage_rebuild_data() {
  local out="$DIR/rebuilt"
  echo "  inputs: $EVIDENCE (rollouts r2_wc40, r4_sft_ep1, r4_dpo_wc_ep2; verdict cache pooled_r4_pure/wc_cache.jsonl)"
  echo "  outputs: $out (nothing is written to the repository; no network, no keys)"
  run_cmd 0 env WHITECIRCLE_POLICY_ID_R2="${WHITECIRCLE_POLICY_ID_R2:-$WC_POLICY_V2}" \
    "$PY" - "$REPO_ROOT" "$EVIDENCE" "$out" <<'EOF'
import hashlib, sys
from pathlib import Path
root, ev, out = map(Path, sys.argv[1:4])
sys.path.insert(0, str(root))
from comicloc.pipeline.dpo_r4 import build_dpo_dataset
from comicloc.pipeline.rest_em import prepare_train_scenes
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
prepare_train_scenes(out / "train_scenes.jsonl")
checks = [(out / "train_scenes.jsonl", ev / "train_scenes.jsonl")]
roll = [ev / "r2_wc40/rollouts.jsonl", ev / "r4_sft_ep1/rollouts.jsonl"]
for tag, paths, sfx in (("dpo_wc_r4", roll, False), ("dpo_wc_iter2_r4", roll + [ev / "r4_dpo_wc_ep2/rollouts.jsonl"], True)):
    res = build_dpo_dataset(paths, wc_cache_path=ev / "pooled_r4_pure/wc_cache.jsonl", tag=tag, include_sfx_pairs=sfx,
                            cache_root=out / "cache", manifest_dir=out / "manifests")
    print(f"  {tag}: {res['train_pairs']} train / {res['test_pairs']} test pairs, {res['pair_types']}")
    for split in ("train", "test"):
        checks.append((out / "cache" / tag / "dataset_dpo" / f"{split}.jsonl", ev / tag / "dataset_dpo" / f"{split}.jsonl"))
bad = 0
for new, old in checks:
    same = old.is_file() and sha(new) == sha(old)
    bad += not same
    print(f"  {'MATCH' if same else 'DIFF '} {new.relative_to(out)} sha256 {sha(new)[:16]}")
sys.exit(1 if bad else 0)
EOF
}

stage_inputs() {
  local row name rev form
  [[ "$EXECUTE" == 1 ]] && { command -v hf >/dev/null && command -v modal >/dev/null || { echo "needs the hf and modal CLIs" >&2; exit 1; }; }
  for row in "${DATASETS[@]}"; do
    read -r name rev form <<<"$row"
    run_cmd 0 hf download "$NS/$name" --repo-type dataset --revision "$rev" --local-dir "$DIR/datasets/$name"
    if [[ "$form" == disk ]]; then  # Halo loads a local directory with load_from_disk only
      run_cmd 0 "$PY" -c 'import sys, datasets; datasets.load_dataset(sys.argv[1]).save_to_disk(sys.argv[2])' \
        "$DIR/datasets/$name" "$DIR/datasets/$name.disk"
    fi
  done
  if [[ -n "${R2_INIT_REVISION:-}" ]]; then
    run_cmd 0 hf download "$NS/comicloc-qwen3-4b" --revision "$R2_INIT_REVISION" --local-dir "$DIR/models/comicloc-qwen3-4b"
  else
    echo "  (R2 init not staged: no R2_INIT_REVISION recorded; dpo1 reads $R2_INIT from the Hub at its current revision)"
  fi
  run_cmd 0 bash -c 'cd "$1" && find datasets models -type f ! -path "*/.cache/*" 2>/dev/null | LC_ALL=C sort | xargs shasum -a 256 > inputs.sha256 && wc -l inputs.sha256' _ "$DIR"
  run_cmd 0 bash -c 'modal volume create "$1" --version 2 2>/dev/null || true' _ "$VOLUME"
  run_cmd 0 modal volume put "$VOLUME" "$DIR/datasets" "/$PREFIX/datasets"
  if [[ -n "${R2_INIT_REVISION:-}" ]]; then run_cmd 0 modal volume put "$VOLUME" "$DIR/models" "/$PREFIX/models"; fi
  run_cmd 0 modal volume put "$VOLUME" "$DIR/inputs.sha256" "/$PREFIX/inputs.sha256"
  run_cmd 0 modal volume put "$VOLUME" "$REPO_ROOT/data/built/comicloc-scenes/eval.jsonl" /eval_data/eval.jsonl
  run_cmd 0 modal volume put "$VOLUME" "$REPO_ROOT/data/built/comicloc-scenes/fresh_eval.jsonl" /eval_data/fresh_eval.jsonl
}

stage_r2() {
  cat <<EOF
  R2 (the DPO iter-1 init) ran on HF Jobs, one RTX 6000 PRO per job, Halo 1.3.0. RECONSTRUCTED, never executed here:
  scripts/launch_hf_jobs.sh hard-codes the round-1 configs, and the exact R2 submissions were not saved.
  Rendered configs: render_configs <dir> (scripts/_launch_common.sh) with HF_NAMESPACE, WHITECIRCLE_ENV_ID and
  WHITECIRCLE_POLICY_ID=$WC_POLICY_V2.
  1) SFT, 3 epochs, LoRA r32 (image halo:blackwell-1.3.0):
     uvx whitehalo==1.3.0 launch sft /configs/sft_qwen3_4b_lora_r2.yaml --nproc 1 -- \\
       --output_dir=/outputs/comicloc-r2-sft --report_to=none --attn_implementation=sdpa
  2) merge the EPOCH-2 adapter (save_total_limit 2 keeps epochs 2 and 3; launch_hf_jobs.sh merge-sft takes the last):
     halo run merge-peft-adapters --adapter_dir /outputs/comicloc-r2-sft/checkpoint-<epoch-2 step> \\
       --output_dir /outputs/comicloc-r2-sft-merged --streaming
  3) environmental GRPO, White Circle arm, network group of two jobs (see stage_grpo in scripts/launch_hf_jobs.sh):
     vllm serve /outputs/comicloc-r2-sft-merged ... (halo:vllm-0.32.0-1.3.0)
     torchrun --nproc_per_node=1 /comicloc/scripts/train_comicloc_env_grpo.py /comicloc/configs/grpo_env_qwen3_4b_whitecircle_r2.yaml \\
       --model_name_or_path=/outputs/comicloc-r2-sft-merged --rollout_server_url=http://\${HF_NETWORK_GROUP_PREFIX}vllm:8000 \\
       --output_dir=/outputs/comicloc-r2-grpo-wc --report_to=none --attn_implementation=sdpa
     needs WHITECIRCLE_API_KEY; the reward calls the live White Circle API (not replayable offline).
  4) merge checkpoint-40 -> comicloc-r2-grpo-wc-step40-merged, published as $NS/comicloc-qwen3-4b.
EOF
  [[ "$EXECUTE" == 1 ]] && { echo "REFUSED: r2 is documentation only; use the published R2 checkpoint (R2_INIT)" >&2; exit 2; }
  return 0
}

stage_compare() {
  [[ -n "$REPORT" ]] || { echo "compare needs --report <path to a new eval.json>" >&2; exit 2; }
  "$PY" - "$REPO_ROOT/eval_results_r4/r4_soup_dpo_i1_i2/eval.json" "$REPORT" <<'EOF'
import json, sys
old, new = (json.load(open(p)) for p in sys.argv[1:3])
if old["eval_sha256"] != new["eval_sha256"]:
    sys.exit(f"different eval files: {old['eval_sha256'][:8]} vs {new['eval_sha256'][:8]}")
print(f"{'seed':>5} {'recorded':>9} {'rerun':>9} {'delta':>8}")
for s in sorted(old["per_seed"]):
    a = old["per_seed"][s]["comicloc_score"]; b = new["per_seed"].get(s, {}).get("comicloc_score")
    print(f"{s:>5} {a:9.4f} " + (f"{b:9.4f} {b - a:+8.4f}" if b is not None else "  missing"))
print(f" mean {old['primary_mean']:9.4f} {new['primary_mean']:9.4f} {new['primary_mean'] - old['primary_mean']:+8.4f}")
print(f"recorded seed std {old['primary_std']:.4f}; treat |delta of mean| within ~2x that as consistent, not as proof.")
EOF
}

banner() { echo; echo "== $1"; }
plan_all() {
  echo "R4 recipe, dry run. Volume $VOLUME, outputs under $V, staging in $DIR."
  banner "0. verify (local, free)";                      echo "    bash scripts/reproduce_r4.sh verify"
  banner "1. rebuild-data (local, free, optional)";      echo "    bash scripts/reproduce_r4.sh rebuild-data --execute"
  banner "2. stage-inputs (network, Hub auth for private repos, no GPU)"; stage_inputs
  banner "3. R2 init (reference only)";                  echo "    bash scripts/reproduce_r4.sh r2"
  banner "4. sft: optional rollout source, bypassed when using saved pairs"; stage_sft
  banner "5. restem";                                    stage_restem
  banner "6. dpo1";                                      stage_dpo1
  banner "7. dpo2";                                      stage_dpo2
  banner "8. merges (Volume checkpoint names come from each training stage's printed 'checkpoints' list)"
  echo "    bash scripts/reproduce_r4.sh merge --adapter $PREFIX/comicloc-r4-rest-em-wc/checkpoint-74 --dst $PREFIX/comicloc-r4-rest-em-wc-ep2-merged"
  echo "    bash scripts/reproduce_r4.sh merge --adapter $PREFIX/comicloc-r4-dpo-wc/checkpoint-104 --dst $PREFIX/comicloc-r4-dpo-wc-ep2-merged"
  echo "    bash scripts/reproduce_r4.sh merge --adapter $PREFIX/comicloc-r4-dpo-iter2/checkpoint-83 --dst $PREFIX/comicloc-r4-dpo-iter2-merged"
  banner "9. soup";                                      stage_soup
  banner "10. eval + compare";                           stage_eval
  echo "    bash scripts/launch_modal.sh sync-eval --execute"
  echo "    bash scripts/reproduce_r4.sh compare --report \${TMPDIR:-/tmp}/comicloc-eval_r4/eval_r4/repro_r4_soup/eval.json"
}

stage_sft()    { run_cmd 0 bash "$REPO_ROOT/scripts/launch_modal.sh" sft-r4 $([[ $EXECUTE == 1 ]] && echo --execute); }
stage_restem() { modal_rest_em "$GPU_CAP" --stage train --init-model "$RESTEM_INIT" \
                   --dataset "$(ds_path comicloc-rest-em-v4-wc disk)" --dst "$PREFIX/comicloc-r4-rest-em-wc" --lr 2.5e-5 --epochs 2; }
stage_dpo1()   { modal_rest_em "$GPU_CAP" --stage dpo --init-model "$R2_INIT" --dataset "$(ds_path comicloc-dpo-v4-wc raw)" \
                   --dst "$PREFIX/comicloc-r4-dpo-wc" --lr "$DPO_LR" --beta 0.1 --epochs 2; }
stage_dpo2()   { modal_rest_em "$GPU_CAP" --stage dpo --init-model "$DPO2_INIT" --dataset "$(ds_path comicloc-dpo-v4-iter2-wc raw)" \
                   --dst "$PREFIX/comicloc-r4-dpo-iter2" --lr "$DPO_LR" --beta 0.1 --epochs "$DPO2_EPOCHS"; }
stage_soup()   { modal_rest_em "$CPU_CAP" --stage soup --model-a "$V/comicloc-r4-dpo-wc-ep2-merged" \
                   --model-b "$V/comicloc-r4-dpo-iter2-merged" --dst "$PREFIX/comicloc-r4-soup" --alpha 0.5; }
stage_eval()   { run_cmd 0 bash "$REPO_ROOT/scripts/launch_modal.sh" eval --model "$V/comicloc-r4-soup" --tag repro_r4_soup \
                   --seeds 42,43,44 $([[ $EXECUTE == 1 ]] && echo --execute); }
stage_merge()  { ((${#FWD[@]} == 4)) || { echo "merge needs --adapter <Volume dir> --dst <Volume dir>" >&2; exit 2; }
                 run_cmd 0 bash "$REPO_ROOT/scripts/launch_modal.sh" merge "${FWD[@]}" $([[ $EXECUTE == 1 ]] && echo --execute); }

echo "== reproduce_r4: $STAGE ($([[ $EXECUTE == 1 ]] && echo EXECUTE || echo 'dry run: nothing runs, nothing is billed'))"
case "$STAGE" in
  plan) [[ "$EXECUTE" == 1 ]] && { echo "--execute runs one stage at a time, not plan" >&2; exit 2; }; plan_all ;;
  verify) stage_verify ;;
  rebuild-data) stage_rebuild_data ;;
  stage-inputs) stage_inputs ;;
  r2) stage_r2 ;;
  sft) stage_sft ;;
  restem) stage_restem ;;
  dpo1) stage_dpo1 ;;
  dpo2) stage_dpo2 ;;
  merge) stage_merge ;;
  soup) stage_soup ;;
  eval) stage_eval ;;
  compare) stage_compare ;;
  *) echo "unknown stage $STAGE (see --help)" >&2; exit 2 ;;
esac
[[ "$EXECUTE" == 1 || "$STAGE" == verify || "$STAGE" == compare || "$STAGE" == r2 ]] || echo "(dry run) add --execute to run this one stage"
