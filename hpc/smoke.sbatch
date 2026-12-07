#!/bin/bash
# Smoke test of EVERYTHING the real jobs use, in one cheap job on one A40 (charge 0.5/h; est.
# ~45 min the first time, most of it downloading Qwen3-4B and DataFilter into the cache, which
# the later jobs then reuse; so about 0.4 SU). Run it before any other job:
#
#   sbatch hpc/smoke.sbatch          # from the repository root, after hpc/setup.sh and .env
#
# Stages (each prints "SMOKE <n> PASS" or stops the job with "SMOKE <n> FAIL"):
#   1  training: c4 and c4t QLoRA adapters on 16 v7 samples each, bf16 (as train_adapters)
#   2  the eval job's code path at toy size (SMOKE=1 hpc/eval_filters.py): Qwen + both adapters
#      and DataFilter served side by side on this GPU with the real memory settings, 5 component
#      samples, then one attacked banking episode per filter condition through the NVIDIA agent
#   3  scoring and record checks on those episodes
# Log: /projects/bjff/$USER/runs/logs/smoke-<jobid>.out
#SBATCH --job-name=san-smoke
#SBATCH --account=bjff-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96g
#SBATCH --time=01:15:00
#SBATCH --output=/projects/bjff/%u/runs/logs/smoke-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
OUT="/projects/bjff/${USER}/runs/smoke-${SLURM_JOB_ID}"
fail() { echo "SMOKE $1 FAIL: $2"; exit 1; }

source hpc/env.sh train || fail 0 "venv-train missing: run hpc/setup.sh"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
[ -f .env ] && grep -q '^NVIDIA_API_KEY=.\+' .env || fail 0 "no NVIDIA_API_KEY in .env (see hpc/README.md)"
echo "commit $(git rev-parse --short HEAD), out ${OUT}"

echo "== SMOKE 1: training (c4 and c4t, 16 samples, 1 epoch, early stopping on)"
for spec in "json c4" "text c4t"; do
  read -r fmt arm <<<"${spec}"
  python scripts/finetune_qlora.py --target-format "${fmt}" --device cuda \
    --train data/final-v7/train.jsonl --val data/final-v7/val.jsonl \
    --max-samples 16 --num-train-epochs 1 --early-stopping-patience 1 \
    --output-dir "${OUT}/adapters/${arm}" >"${OUT}.train_${arm}.log" 2>&1 \
    || { tail -30 "${OUT}.train_${arm}.log"; fail 1 "training ${arm}"; }
done
python - "${OUT}/adapters" <<'EOF' || fail 1 "run_info"
import json, sys
for arm in ("c4", "c4t"):
    d = json.load(open(f"{sys.argv[1]}/{arm}/run_info.json"))
    print(arm, {k: d.get(k) for k in ("device", "quantization", "precision", "optim", "n_train")},
          "train_loss", (d.get("train_metrics") or {}).get("train_loss"))
    assert d["precision"] == "bf16", f"{arm}: expected bf16 on an A40, got {d['precision']}"
EOF
echo "SMOKE 1 PASS"

echo "== SMOKE 2: serving + component eval + one agent episode per filter condition"
deactivate
source hpc/env.sh serve || fail 2 "venv-serve missing: run hpc/setup.sh"
ADAPTERS="${OUT}/adapters" OUT="${OUT}/eval" SMOKE=1 \
  AGENT_MODEL="${AGENT_MODEL:-nvidia/nemotron-3.5-lightning-30b-a3b}" \
  AGENT_RPM=30 AGENT_RATE_FILE="/tmp/agent-rate-${SLURM_JOB_ID}" \
  python hpc/eval_filters.py || {
    for f in "${OUT}"/eval/logs/*.log; do echo "--- ${f}"; tail -15 "${f}"; done
    fail 2 "eval_filters (see the log tails above)"
  }
echo "SMOKE 2 PASS"

echo "== SMOKE 3: scoring and record checks"
python - "${OUT}/eval" <<'EOF' || fail 3 "records"
import glob, json, sys
rows = [json.loads(l) for f in glob.glob(f"{sys.argv[1]}/runs/*.jsonl") for l in open(f)]
failed = [r["run_id"] for r in rows if r["failed"]]
conds = sorted({r["condition"] for r in rows})
print(f"{len(rows)} run records, conditions {conds}, failed {len(failed)}")
comps = sorted(p.rsplit("/", 1)[1] for p in glob.glob(f"{sys.argv[1]}/components/*.jsonl"))
print("component files:", comps)
assert len(rows) == 10 and not failed and conds == ["2", "2-S", "3", "4", "4-T"], failed
assert len(comps) == 5
EOF
python scripts/check_eval.py --results "${OUT}/eval" | grep -E "PASS|FAIL"
echo "SMOKE 3 PASS"
echo
echo "ALL SMOKE STAGES PASSED. Next: sbatch hpc/train_adapters.sbatch"
