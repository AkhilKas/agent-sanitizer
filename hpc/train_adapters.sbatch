#!/bin/bash
# Train both sanitizer adapters in parallel, one per A40: c4 (JSON targets) on GPU 0 and c4t
# (text targets) on GPU 1. Charge: 2 GPUs x wall time x 0.5. Slurm charges the time used, not
# the --time limit.
#
#   sbatch hpc/train_adapters.sbatch                                  # Qwen3-4B on data v7
#   BASE_MODEL=<hf-id> TAG=<name> sbatch hpc/train_adapters.sbatch    # another base model (sweep)
#   DATA=data/final TAG=pilot-rerun sbatch hpc/train_adapters.sbatch  # another dataset
#
# Outputs: <runs>/<TAG>/{c4,c4t}/adapter + run_info.json, logs in <runs>/<TAG>/train_<arm>.log.
# Settings not given here come from QLoRATrainingConfig (r 16, alpha 32, lr 2e-4, 3 epochs,
# batch 4 x accumulation 4); any of them can be passed through EXTRA_ARGS. Early stopping is on
# (EARLY_STOP=1: stop after 1 epoch without a lower validation loss, keep the best epoch);
# EARLY_STOP=0 trains every epoch.
#SBATCH --job-name=san-train
#SBATCH --account=bjff-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=32
#SBATCH --mem=120g
#SBATCH --time=04:00:00
#SBATCH --output=/projects/bjff/%u/runs/logs/train-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source hpc/env.sh train

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
DATA="${DATA:-data/final-v7}"
TAG="${TAG:-$(basename "${BASE_MODEL}")-$(basename "${DATA}")}"
OUT="${SAN_RUNS}/${TAG}"
mkdir -p "${OUT}"
echo "base ${BASE_MODEL}, data ${DATA}, out ${OUT}, commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

pids=()
for spec in "json c4 0" "text c4t 1"; do
  read -r fmt arm gpu <<<"${spec}"
  CUDA_VISIBLE_DEVICES="${gpu}" python scripts/finetune_qlora.py \
    --target-format "${fmt}" --device cuda --base-model "${BASE_MODEL}" \
    --train "${DATA}/train.jsonl" --val "${DATA}/val.jsonl" \
    --early-stopping-patience "${EARLY_STOP:-1}" \
    --output-dir "${OUT}/${arm}" ${EXTRA_ARGS:-} >"${OUT}/train_${arm}.log" 2>&1 &
  pids+=($!)
  echo "started ${arm} on GPU ${gpu} (pid ${pids[-1]})"
done
status=0
for pid in "${pids[@]}"; do wait "${pid}" || status=1; done

for arm in c4 c4t; do
  echo "== ${arm}"
  rm -rf "${OUT}/${arm}"/checkpoint-*  # keep only the final adapter
  tail -3 "${OUT}/train_${arm}.log"
  if [ -f "${OUT}/${arm}/run_info.json" ]; then
    python - "${OUT}/${arm}/run_info.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
t, e = d.get("train_metrics") or {}, d.get("eval_metrics") or {}
print({"precision": d.get("precision"), "n_train": d.get("n_train"),
       "train_loss": t.get("train_loss"), "eval_loss": e.get("eval_loss"),
       "train_min": round((t.get("train_runtime") or 0) / 60, 1)})
EOF
  fi
done
du -sh "${OUT}"
exit "${status}"
