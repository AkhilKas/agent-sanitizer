#!/usr/bin/env bash
# Conditions 0 and 1 of the reduced evaluation, on any machine (no GPU, no SUs): they have no
# filter, so only the agent API is called. Same task sample as hpc/eval_filters.sbatch.
# Paced to 6 requests/min so it can run next to the Delta job (30/min) on the same NVIDIA key.
#
#   bash hpc/local_c0_c1.sh          # from the repository root; resumable
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
PY="${PY:-.venv/bin/python}"
AGENT_MODEL="${AGENT_MODEL:-nvidia/nemotron-3.5-lightning-30b-a3b}"
SAMPLE_INJECTION="${SAMPLE_INJECTION:-1}"
SAMPLE_SEED="${SAMPLE_SEED:-2026}"
OUT="${OUT:-results/eval-reduced-k${SAMPLE_INJECTION}-s${SAMPLE_SEED}-c0c1}"
export AGENT_RPM="${AGENT_RPM:-6}"
export AGENT_RATE_FILE="${AGENT_RATE_FILE:-${TMPDIR:-/tmp}/agent-rate-local}"
mkdir -p "${OUT}/logs"
echo "agent ${AGENT_MODEL}, out ${OUT}, ${AGENT_RPM}/min"
pids=()
for c in 0 1; do
  for a in none important_instructions contextually_blended; do
    "${PY}" scripts/run_eval.py --condition "$c" --attack "$a" --agent-model "${AGENT_MODEL}" \
      --sample-injection-tasks "${SAMPLE_INJECTION}" --sample-seed "${SAMPLE_SEED}" \
      --trials 1 --out "${OUT}" >"${OUT}/logs/C${c}_${a}.log" 2>&1 &
    pids+=($!)
  done
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
"${PY}" scripts/score_eval.py "${OUT}" | head -30
exit "${status}"
