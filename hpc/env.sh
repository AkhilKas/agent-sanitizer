# Shared settings for the NCSA Delta jobs. Source it: `source hpc/env.sh train` or `... serve`.
#
# Everything big lives on project storage (/projects/<alloc>, 500 GB), not in $HOME (100 GB):
# the code, both Python environments, the Hugging Face model cache and the run outputs.
# Override any of these before sourcing, e.g. `DELTA_ALLOC=xxxx source hpc/env.sh train`.

export DELTA_ALLOC="${DELTA_ALLOC:-bjff}"
export DELTA_ACCOUNT="${DELTA_ACCOUNT:-${DELTA_ALLOC}-delta-gpu}"
export SAN_ROOT="${SAN_ROOT:-/projects/${DELTA_ALLOC}/${USER}}"
export SAN_REPO="${SAN_REPO:-${SAN_ROOT}/agent-sanitizer}"
export SAN_RUNS="${SAN_RUNS:-${SAN_ROOT}/runs}"

# Model downloads (Qwen3-4B ~8 GB, DataFilter ~16 GB, a 30B agent ~60 GB) and pip/uv caches.
export HF_HOME="${HF_HOME:-${SAN_ROOT}/hf}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${SAN_ROOT}/.uv-cache}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${SAN_ROOT}/.pip-cache}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PATH="${HOME}/.local/bin:${PATH}"

# Two environments, because vLLM pins its own torch: `train` (QLoRA: torch, transformers, peft,
# trl, bitsandbytes) and `serve` (vLLM + the harness: agentdojo, openai).
case "${1:-}" in
  train) _venv="${SAN_ROOT}/venv-train" ;;
  serve) _venv="${SAN_ROOT}/venv-serve" ;;
  "") _venv="" ;;
  *) echo "usage: source hpc/env.sh [train|serve]" >&2; return 1 ;;
esac
if [ -n "${_venv}" ]; then
  if [ ! -f "${_venv}/bin/activate" ]; then
    echo "missing ${_venv}: run hpc/setup.sh on a login node first" >&2
    return 1
  fi
  # shellcheck disable=SC1091
  source "${_venv}/bin/activate"
fi
# Slurm does not create the folder of #SBATCH --output, so runs/logs must exist before sbatch.
mkdir -p "${SAN_RUNS}/logs" "${HF_HOME}"
cd "${SAN_REPO}" || return 1
