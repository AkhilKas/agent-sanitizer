#!/bin/bash
# Train ONE sanitizer adapter on one A40 in pieces that fit Delta's 1-hour interactive jobs.
# Each job trains for up to STOP_AFTER minutes (default 45), saves a checkpoint and stops; the next
# job continues from it (scripts/finetune_qlora.py --resume). Submit the same command again until
# the log says TRAINING COMPLETE. Interactive partitions allow one job per user, so submit the
# next piece only after the previous one has ended.
#
#   ARM=c4  sbatch hpc/train_one.sbatch      # JSON targets (Condition 4); repeat until complete
#   ARM=c4t sbatch hpc/train_one.sbatch      # text targets (Condition 4-T)
#
# Same base model, data, settings and output folder as train_adapters.sbatch, so either job can
# finish what the other started. Charge: 1 GPU x wall time x 1.0 on gpuA40x4-interactive. To use
# the cheaper preemptible queue instead (0.25; a preempted piece loses at most SAVE_EVERY steps):
#   ARM=c4 sbatch --partition=gpuA40x4-preempt hpc/train_one.sbatch
#SBATCH --job-name=san-train1
#SBATCH --account=bjff-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56g
#SBATCH --time=01:00:00
#SBATCH --output=/projects/bjff/%u/runs/logs/train1-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source hpc/env.sh train

case "${ARM:-}" in
  c4) fmt=json ;;
  c4t) fmt=text ;;
  *) echo "set ARM=c4 or ARM=c4t" >&2; exit 2 ;;
esac
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
DATA="${DATA:-data/final-v7}"
TAG="${TAG:-$(basename "${BASE_MODEL}")-$(basename "${DATA}")}"
OUT="${SAN_RUNS}/${TAG}"
mkdir -p "${OUT}"
echo "arm ${ARM}, base ${BASE_MODEL}, data ${DATA}, out ${OUT}/${ARM}, commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv

# Appends, so the log of every piece stays in one file.
python scripts/finetune_qlora.py \
  --target-format "${fmt}" --device cuda --base-model "${BASE_MODEL}" \
  --train "${DATA}/train.jsonl" --val "${DATA}/val.jsonl" \
  --early-stopping-patience "${EARLY_STOP:-1}" \
  --resume --save-every-steps "${SAVE_EVERY:-50}" --stop-after-minutes "${STOP_AFTER:-45}" \
  --output-dir "${OUT}/${ARM}" ${EXTRA_ARGS:-} >>"${OUT}/train_${ARM}.log" 2>&1 \
  || { tail -30 "${OUT}/train_${ARM}.log"; exit 1; }

grep -E "resuming from|TRAINING (PAUSED|COMPLETE)|adapter ->" "${OUT}/train_${ARM}.log" | tail -3
if [ -f "${OUT}/${ARM}/run_info.json" ]; then
  python - "${OUT}/${ARM}/run_info.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
e, s = d.get("eval_metrics") or {}, d.get("early_stopping") or {}
print("TRAINING COMPLETE", {"precision": d.get("precision"), "n_train": d.get("n_train"),
      "eval_loss": e.get("eval_loss"), "epochs_run": s.get("epochs_run"),
      "best_checkpoint": s.get("best_checkpoint")})
EOF
  rm -rf "${OUT}/${ARM}"/checkpoint-*  # the adapter is saved; checkpoints are no longer needed
else
  echo "NOT DONE YET: submit the same command again (ARM=${ARM} sbatch hpc/train_one.sbatch)"
fi
