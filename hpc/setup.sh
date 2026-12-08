#!/usr/bin/env bash
# One-time setup on a Delta LOGIN node (no GPU needed, charges no SUs):
#   bash hpc/setup.sh            # after cloning the repo to /projects/<alloc>/$USER/agent-sanitizer
#
# Installs uv into ~/.local/bin, then builds two Python 3.12 environments on project storage:
#   venv-train  the repo with [train]          for scripts/finetune_qlora.py
#   venv-serve  the repo with [agentdojo,serve] for vLLM and scripts/run_eval.py etc.
# Rerunning it is safe; it updates both environments.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/env.sh"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version

for name in train serve; do
  venv="${SAN_ROOT}/venv-${name}"
  [ -d "${venv}" ] || uv venv --python 3.12 "${venv}"
  extras=$([ "${name}" = train ] && echo "dev,train" || echo "dev,agentdojo,serve")
  echo "== venv-${name}: .[${extras}]"
  VIRTUAL_ENV="${venv}" uv pip install --python "${venv}/bin/python" -e "${SAN_REPO}[${extras}]"
done

"${SAN_ROOT}/venv-train/bin/python" -c "import torch, transformers, peft, bitsandbytes as b; print('train:', torch.__version__, transformers.__version__, peft.__version__, b.__version__)"
"${SAN_ROOT}/venv-serve/bin/python" -c "import vllm, agentdojo, importlib.metadata as m; print('serve: vllm', vllm.__version__, 'agentdojo', m.version('agentdojo'))"
echo
echo "Done. Next: sbatch hpc/smoke.sbatch   (about 0.4 SU on an A40, ~45 min the first time)"
echo "Model downloads go to ${HF_HOME}. For gated models: huggingface-cli login (token stored there)."
