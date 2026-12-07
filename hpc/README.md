# NCSA Delta: train and screen sanitizer models

Delta (ACCESS allocation `bjff-delta-gpu`) replaces Kaggle's T4s for training: A40 and A100
GPUs support bf16, so the T4 workarounds (fp16, batch 1) are not needed. Jobs run through
Slurm. Submit them from the repository root on a login node.

## Budget

The allocation is a **shared course pool**: 100 SU in total, 74 left on 2026-12-07, and other
users draw from the same balance. Plan against the share the group agrees on, not the balance.
Run the smoke test before any long job, and check `jobcharge` after each one. One SU is one A100
GPU-hour. Other partitions use a charge factor:

| Partition | GPU | Charge per GPU-hour | Use it for |
|---|---|---|---|
| `gpuA40x4` | A40, 48 GB | 0.5 | training, the model sweep, the smoke test (default here) |
| `gpuA100x4` | A100, 40 GB | 1.0 | only if A40s queue for long |
| `gpuH200x8` | H200, 141 GB | 3.0 | avoid |
| `*-interactive` | | higher | avoid, except for short tests |

Rough costs, estimated from the Kaggle runs and not yet measured on Delta:

| Job | GPUs | Estimate |
|---|---|---|
| `smoke.sbatch` | 1 A40, ~30 min | ~0.3 SU |
| `train_adapters.sbatch`, Qwen3-4B on v7 (3,265 examples) | 2 A40 | ~2–4 SU |
| the same for each extra base model in the sweep | 2 A40 | ~2–4 SU each |
| the full FP2 study (~58,000 episodes) with a locally served agent | | over 100 SU: not feasible here |
| a reduced, pre-registered evaluation (~4,500 episodes) | | ~5–20 SU: agree on it first |

Check what a job cost with `accounts` (balance) and
`jobcharge bjff-delta-gpu -d <days>`. Cancel a stuck job with `scancel <jobid>`.

## One-time setup (login node, no SUs)

```bash
mkdir -p /projects/bjff/$USER && cd /projects/bjff/$USER
git clone https://github.com/AkhilKas/agent-sanitizer.git   # private: needs a GitHub token or SSH key
cd agent-sanitizer
bash hpc/setup.sh
```

Everything goes under `/projects/bjff/$USER` (500 GB), not `$HOME` (100 GB):

| Path | What |
|---|---|
| `agent-sanitizer/` | the code (`git pull` to update) |
| `venv-train/`, `venv-serve/` | Python 3.12 environments: QLoRA training, and vLLM + the harness (vLLM pins its own torch) |
| `hf/` | Hugging Face model cache (`HF_HOME`) |
| `runs/<tag>/` | adapters, run info, logs; `runs/logs/` holds the Slurm output |

`hpc/env.sh` sets these paths. Every job sources it.

## Jobs

```bash
sbatch hpc/smoke.sbatch                     # first: QLoRA on 32 samples + vLLM serves the adapter
sbatch hpc/train_adapters.sbatch            # c4 + c4t, Qwen3-4B-Instruct-2507, data/final-v7
BASE_MODEL=<hf-id> TAG=<name> sbatch hpc/train_adapters.sbatch   # one base model of the sweep
squeue -u $USER                             # queue
tail -f /projects/bjff/$USER/runs/logs/train-<jobid>.out
```

### The reduced evaluation (decision D11)

```bash
# 1. adapters on data v7 (early stopping on), ~2-4 SU
sbatch hpc/train_adapters.sbatch
# 2. filter conditions on one A40; the agent is NVIDIA's API at 30 requests/min, ~4 SU, cap 6 SU
ADAPTERS=/projects/bjff/$USER/runs/Qwen3-4B-Instruct-2507-final-v7 sbatch hpc/eval_filters.sbatch
# 3. Conditions 0 and 1, on a laptop (no SUs, 6 requests/min so both stay under the key's limit)
bash hpc/local_c0_c1.sh
```

Before step 2, put `NVIDIA_API_KEY=...` in `.env` at the repository root on Delta and run
`chmod 600 .env`. Other users of the allocation can read project storage, so keep the key file
private.

`train_adapters.sbatch` trains c4 on GPU 0 and c4t on GPU 1 at the same time. Settings not
passed come from `QLoRATrainingConfig` (r 16, alpha 32, lr 2e-4, 3 epochs, batch 4 ×
accumulation 4). Pass others with `EXTRA_ARGS="--num-train-epochs 2"`. For gated models, run
`huggingface-cli login` once on a login node.

The vLLM helpers in `agent_sanitizer.serving.vllm_procs` work here unchanged (process-group
start and stop, readiness check, parallel runs). The smoke test uses them.
