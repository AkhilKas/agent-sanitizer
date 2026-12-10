#!/bin/bash
# Reduced evaluation of the filter conditions on ONE A40 (charge 0.5 per hour). The agent runs on
# NVIDIA's free API, so the job's length, and hence its cost, is set by the request rate:
# ~2,000 episodes x ~7 agent calls / 30 per minute ~ 8 h ~ 4 SU (estimate). Capped at 12 h
# (6 SU); a cut-off run resumes when resubmitted. See hpc/eval_filters.py and DECISIONS D11.
#
#   ADAPTERS=/projects/bjff/$USER/runs/<train-tag> sbatch hpc/eval_filters.sbatch
#
# Condition 3 (DataFilter) alone needs no adapters and fits 1-hour interactive pieces; resubmit
# until all its episodes are done (about 2 pieces with SPLIT_SUITES=1):
#   CONDITIONS=3 COMPONENTS=0 SPLIT_SUITES=1 sbatch --partition=gpuA40x4-interactive \
#     --time=01:00:00 hpc/eval_filters.sbatch
#
# Needs NVIDIA_API_KEY in the repository's .env (chmod 600) on Delta.
#SBATCH --job-name=san-eval
#SBATCH --account=bjff-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56g
#SBATCH --time=12:00:00
#SBATCH --output=/projects/bjff/%u/runs/logs/eval-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source hpc/env.sh serve

export CONDITIONS="${CONDITIONS:-2 2-S 3 4 4-T}"
if [ "${CONDITIONS}" != "3" ]; then
  export ADAPTERS="${ADAPTERS:?set ADAPTERS to the training output folder (with c4/ and c4t/)}"
fi
export AGENT_MODEL="${AGENT_MODEL:-nvidia/nemotron-3.5-lightning-30b-a3b}"
export SAMPLE_INJECTION="${SAMPLE_INJECTION:-1}"
export SAMPLE_SEED="${SAMPLE_SEED:-2026}"
export OUT="${OUT:-${SAN_RUNS}/eval-reduced-k${SAMPLE_INJECTION}-s${SAMPLE_SEED}}"
# Free tier: ~40 requests/min per key (forum reports). 30 here leaves room for the local C0/C1
# run (hpc/local_c0_c1.sh uses 6). The pacing is shared by every process on this node.
export AGENT_RPM="${AGENT_RPM:-30}"
export AGENT_RATE_FILE="${AGENT_RATE_FILE:-/tmp/agent-rate-${SLURM_JOB_ID}}"
echo "conditions ${CONDITIONS}, agent ${AGENT_MODEL}, adapters ${ADAPTERS:-none}, out ${OUT}, ${AGENT_RPM}/min, commit $(git rev-parse --short HEAD)"
python hpc/eval_filters.py
