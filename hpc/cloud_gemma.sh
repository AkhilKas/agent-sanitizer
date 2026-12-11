#!/usr/bin/env bash
# The Gemma 4 sanitizer study on ONE rented bf16 GPU (e.g. a Brev L40S, 44-48 GB), unattended:
#
#   cd ~/workspace/agent-sanitizer
#   ROOT=~/workspace nohup bash hpc/cloud_gemma.sh >> ~/workspace/gemma.log 2>&1 &
#   tail -f ~/workspace/gemma.log            # safe to disconnect; rerunning resumes every stage
# ROOT holds the environments, model cache, runs and the results archive (default $HOME); on Brev
# use ~/workspace, which survives a stop.
#
# Stages (each skips work already done, so a rerun after a failure or a reboot continues):
#   0  checks: a bf16 GPU, the agent key in .env
#   1  two Python environments (training; vLLM + harness), as on Delta
#   2  smoke: 16-sample Gemma adapters, served by vLLM with LoRA, one attacked episode per
#      condition through the agent; stops here if anything is broken (~20 min)
#   3  train c4, then c4t, on data v7 with early stopping (2 x 8 accumulation = batch 16)
#   4  component eval and agent episodes for Conditions 2, 2-S, 4, 4-T with Gemma as sanitizer
#   5  with RERUN_BASELINES=1 (default for OpenRouter): Conditions 0, 1 and 3 again through the
#      same agent host, so all seven conditions of this study share one agent setup
#   6  results and adapters packed into ~/gemma-results.tgz
#
# The reduced evaluation D11 (1 injection task per suite, seed 2026, 1 trial); decision D12.
#
# Agent endpoint, from .env (chmod 600):
#   AGENT_PROVIDER=openrouter  OPENROUTER_API_KEY=...   nvidia/nemotron-3.5-lightning, pinned to
#                                                        CoreWeave bf16 (default)
#   AGENT_PROVIDER=nvidia      NVIDIA_API_KEY=...       the free API (30/min); baselines reused
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO="$(pwd)"
ROOT="${ROOT:-$HOME}"
export HF_HOME="${HF_HOME:-$ROOT/hf}" UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.uv-cache}"
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="$HOME/.local/bin:$PATH"
RUNS="${RUNS:-$ROOT/runs}"
BASE_MODEL="${BASE_MODEL:-google/gemma-4-E4B-it}"
TAG="${TAG:-$(basename "$BASE_MODEL")-final-v7}"
ADAPTERS="$RUNS/$TAG"
OUT="${OUT:-$RUNS/eval-$(basename "$BASE_MODEL")-k1-s2026}"
mkdir -p "$RUNS" "$HF_HOME"
say() { echo; echo "== $(date -u +%H:%M) $*"; }
fail() { echo "FAILED at stage $1: $2"; exit 1; }

say "STAGE 0: checks"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
[ "${cap%%.*}" -ge 8 ] || fail 0 "compute capability $cap: no bf16 (needs an Ampere or newer GPU)"
# vLLM 0.35 is built for CUDA 13 only, which needs NVIDIA driver 580+ ("CUDA Version: 13.x" in
# nvidia-smi). An older driver can't run it, whatever torch is installed: pick another machine.
driver_cuda=$(nvidia-smi | grep -oE 'CUDA Version: [0-9.]+' | grep -oE '[0-9.]+$' || echo 0)
echo "driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1), CUDA $driver_cuda"
[ "${driver_cuda%%.*}" -ge 13 ] || fail 0 "the NVIDIA driver supports CUDA $driver_cuda; vLLM needs 13+ (driver 580+). Use an instance with a newer driver."
[ -f .env ] || fail 0 "no .env (see hpc/BREV.md)"
set -a; source .env; set +a
PROVIDER="${AGENT_PROVIDER:-openrouter}"
case "$PROVIDER" in
  openrouter)
    [ -n "${OPENROUTER_API_KEY:-}" ] || fail 0 "OPENROUTER_API_KEY missing in .env"
    export NVIDIA_API_KEY="$OPENROUTER_API_KEY" NVIDIA_BASE_URL="https://openrouter.ai/api/v1"
    export AGENT_MODEL="${AGENT_MODEL:-nvidia/nemotron-3.5-lightning}"
    # Every request to one host, at bf16 only, and only if it supports every parameter we send. If
    # the host stops serving bf16, requests fail instead of silently moving to another precision
    # (DeepInfra switched this model from bf16 to fp4 on 2026-12-10).
    pin='{"provider": {"only": ["coreweave"], "quantizations": ["bf16"], "allow_fallbacks": false, "require_parameters": true}}'
    export AGENT_EXTRA_BODY="${AGENT_EXTRA_BODY:-$pin}"
    export AGENT_RPM="${AGENT_RPM:-120}"
    RERUN_BASELINES="${RERUN_BASELINES:-1}" ;;
  nvidia)
    [ -n "${NVIDIA_API_KEY:-}" ] || fail 0 "NVIDIA_API_KEY missing in .env"
    export AGENT_MODEL="${AGENT_MODEL:-nvidia/nemotron-3.5-lightning-30b-a3b}"
    export AGENT_RPM="${AGENT_RPM:-30}"
    RERUN_BASELINES="${RERUN_BASELINES:-0}" ;;
  *) fail 0 "AGENT_PROVIDER must be openrouter or nvidia" ;;
esac
export AGENT_RATE_FILE="$ROOT/.agent-rate" SAMPLE_INJECTION=1 SAMPLE_SEED=2026
echo "base $BASE_MODEL, agent $AGENT_MODEL via $PROVIDER (${AGENT_RPM}/min), out $OUT"
echo "commit $(git rev-parse --short HEAD 2>/dev/null || cat COMMIT 2>/dev/null || echo unknown)"

say "STAGE 1: environments"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv self update -q 2>/dev/null || true  # --torch-backend needs a recent uv
uv --version
nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | sed 's/^/NVIDIA driver /'
# --torch-backend=auto: uv picks the PyTorch build (CUDA version) this machine's driver supports.
# The default PyPI build can need a newer driver than the cloud image has, and then torch sees
# no GPU. A torch that still sees none is reinstalled once, then the stage fails.
cuda_ok() { "$1" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; }
for name in train serve; do
  venv="$ROOT/venv-$name"
  [ -d "$venv" ] || uv venv -q --python 3.12 "$venv"
  extras=$([ "$name" = train ] && echo "dev,train" || echo "dev,agentdojo,serve")
  uv pip install -q --python "$venv/bin/python" --torch-backend=auto -e "$REPO[$extras]"
  if ! cuda_ok "$venv/bin/python"; then
    echo "venv-$name: torch sees no GPU; reinstalling torch for this driver"
    uv pip install -q --python "$venv/bin/python" --torch-backend=auto --reinstall-package torch \
      -e "$REPO[$extras]"
  fi
  cuda_ok "$venv/bin/python" || {
    "$venv/bin/python" -c "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda); torch.zeros(1).cuda()" || true
    fail 1 "venv-$name: torch cannot use the GPU (see the error above)"
  }
done
TRAIN_PY="$ROOT/venv-train/bin/python"
SERVE_PY="$ROOT/venv-serve/bin/python"
"$TRAIN_PY" -c "import torch, transformers, peft; print('train: torch', torch.__version__, 'CUDA', torch.version.cuda, 'transformers', transformers.__version__, 'peft', peft.__version__)"
"$SERVE_PY" -c "import vllm, importlib.metadata as m; print('serve: vllm', vllm.__version__, 'agentdojo', m.version('agentdojo'))"

train() {  # train <arm> <out-dir> [extra args...]
  local arm="$1" dir="$2"; shift 2
  local fmt=$([ "$arm" = c4 ] && echo json || echo text)
  "$TRAIN_PY" scripts/finetune_qlora.py --target-format "$fmt" --device cuda \
    --base-model "$BASE_MODEL" --train data/final-v7/train.jsonl --val data/final-v7/val.jsonl \
    --early-stopping-patience 1 --resume --save-every-steps 50 --output-dir "$dir/$arm" "$@"
}
evaluate() {  # evaluate <out> <adapters> <conditions> [env...]
  local out="$1" adapters="$2" conditions="$3"; shift 3
  # PATH: eval_filters.py starts the servers with the `vllm` command from venv-serve
  env PATH="$ROOT/venv-serve/bin:$PATH" \
    OUT="$out" ADAPTERS="$adapters" CONDITIONS="$conditions" SANITIZER_BASE_MODEL="$BASE_MODEL" \
    C4_NAME=gemma-c4 C4T_NAME=gemma-c4t SPLIT_SUITES=1 "$@" "$SERVE_PY" hpc/eval_filters.py
}

say "STAGE 2: smoke"
SMOKE_DIR="$RUNS/smoke-$(basename "$BASE_MODEL")"
if [ ! -f "$SMOKE_DIR/PASSED" ]; then
  for arm in c4 c4t; do
    train "$arm" "$SMOKE_DIR/adapters" --max-samples 16 --num-train-epochs 1 \
      > "$SMOKE_DIR.train_$arm.log" 2>&1 || { tail -30 "$SMOKE_DIR.train_$arm.log"; fail 2 "training $arm"; }
  done
  evaluate "$SMOKE_DIR/eval" "$SMOKE_DIR/adapters" "2 2-S 4 4-T" SMOKE=1 \
    || fail 2 "serving or an episode (logs in $SMOKE_DIR/eval/logs)"
  "$SERVE_PY" - "$SMOKE_DIR/eval" <<'EOF' || fail 2 "run records"
import collections, glob, json, sys
rows = [json.loads(l) for f in glob.glob(f"{sys.argv[1]}/runs/*.jsonl") for l in open(f)]
failed = [r["run_id"] for r in rows if r["failed"]]
hosts = collections.Counter(
    json.loads(l).get("provider") for f in glob.glob(f"{sys.argv[1]}/telemetry/*.jsonl")
    for l in open(f) if '"agent_llm"' in l
)
print(f"{len(rows)} run records, failed {len(failed)}, agent hosts {dict(hosts)}")
# 4 attacked episodes plus the 4 injection-capability checks (one per condition)
assert len(rows) == 8 and not failed, failed
EOF
  touch "$SMOKE_DIR/PASSED"
fi
echo "SMOKE PASSED"

say "STAGE 3: training (c4, then c4t)"
# One adapter at a time, 2 samples per step x 8 accumulation steps (the effective batch of 16 of
# QLoRATrainingConfig's 4 x 4). Gemma 4's 262k-token vocabulary makes the loss's float logits
# large: at 4 samples per step one adapter alone ran out of memory on a 44 GB L40S (40 GB used,
# 7.6 GB more requested), and two at once did too. TRAIN_ARGS overrides.
TRAIN_ARGS="${TRAIN_ARGS:---per-device-train-batch-size 2 --gradient-accumulation-steps 8}"
mkdir -p "$ADAPTERS"
for arm in c4 c4t; do
  if [ ! -f "$ADAPTERS/$arm/run_info.json" ]; then
    # shellcheck disable=SC2086
    train "$arm" "$ADAPTERS" $TRAIN_ARGS >> "$ADAPTERS/train_$arm.log" 2>&1 \
      || { tail -15 "$ADAPTERS/train_$arm.log"; fail 3 "training $arm (log $ADAPTERS/train_$arm.log)"; }
  fi
  rm -rf "$ADAPTERS/$arm"/checkpoint-*
  "$TRAIN_PY" -c "import json,sys; d=json.load(open(sys.argv[1])); e=d['early_stopping']; print('$arm', {'epochs_run': e['epochs_run'], 'best_eval_loss': e['best_eval_loss'], 'train_min': round(d['train_metrics'].get('train_runtime', 0)/60, 1)})" "$ADAPTERS/$arm/run_info.json"
done

say "STAGE 4: Conditions 2, 2-S, 4, 4-T with $BASE_MODEL"
evaluate "$OUT" "$ADAPTERS" "2 2-S 4 4-T" || fail 4 "some runs failed; rerun this script to resume"

if [ "$RERUN_BASELINES" = 1 ]; then
  say "STAGE 5: Conditions 0, 1 and 3 through the same agent host"
  mkdir -p "$OUT/logs"
  base_pids=()
  for c in 0 1; do
    for a in none important_instructions contextually_blended; do
      for s in workspace banking slack travel; do
        "$SERVE_PY" scripts/run_eval.py --condition "$c" --attack "$a" --suites "$s" \
          --agent-model "$AGENT_MODEL" --sample-injection-tasks 1 --sample-seed 2026 --trials 1 \
          --out "$OUT" > "$OUT/logs/C${c}_${a}_${s}.log" 2>&1 &
        base_pids+=($!)
      done
    done
  done
  evaluate "$OUT" "$ADAPTERS" "3" COMPONENTS=0 || fail 5 "Condition 3 runs failed; rerun to resume"
  base_failed=0
  for pid in "${base_pids[@]}"; do wait "$pid" || base_failed=$((base_failed + 1)); done
  [ "$base_failed" = 0 ] || fail 5 "$base_failed Condition 0/1 runs failed (logs in $OUT/logs); rerun to resume"
fi

say "STAGE 6: score, check, pack"
"$SERVE_PY" scripts/score_eval.py "$OUT" | tail -40
"$SERVE_PY" scripts/check_eval.py --results "$OUT" | tail -8 || true
tar -czf "$ROOT/gemma-results.tgz" --exclude='checkpoint-*' -C "$RUNS" "$(basename "$OUT")" "$TAG"
ls -lh "$ROOT/gemma-results.tgz"
echo "ALL STAGES DONE. Copy $ROOT/gemma-results.tgz off the machine, then stop and delete it."
