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
| `gpuA40x4-interactive` | A40, 48 GB | 1.0 | jobs up to 1 hour, one per user; starts far sooner than the full regular queue (smoke test, training in pieces) |
| `gpuA40x4-preempt` | A40, 48 GB | 0.25 | resumable jobs only: another job can stop yours after 10 minutes |

Rough costs, estimated from the Kaggle runs and not yet measured on Delta:

| Job | GPUs | Estimate |
|---|---|---|
| `smoke.sbatch` | 1 A40; measured 32 min in the interactive queue (models downloaded beforehand) | 0.53 SU |
| `train_one.sbatch`, c4 then c4t, in 1-hour interactive pieces | 1 A40 | ~4–5 SU |
| `train_adapters.sbatch`, Qwen3-4B on v7 (3,265 examples) | 2 A40 | ~2–4 SU |
| the same for each extra base model in the sweep | 2 A40 | ~2–4 SU each |
| the full FP2 study (~58,000 episodes) with a locally served agent | | over 100 SU: not feasible here |
| a reduced, pre-registered evaluation (~4,500 episodes) | | ~5–20 SU: agree on it first |

**Keep CPU and memory within one GPU's share.** An A40 node has 4 GPUs, 64 cores and 256 GB of
memory, so a GPU's share is 16 cores and about 64 GB. A larger request makes the job harder to
place, and seems to be billed as more GPUs: a smoke job asking for 96 GB showed `billing=768` in
`scontrol show job`. The jobs here ask for at most 8 CPUs and 56 GB per GPU. This allocation's
fair-share priority is low, so a small, short request also starts sooner, because the scheduler
can fit it into gaps between larger jobs (backfill). Override for a single job with, for example,
`sbatch --mem=48g hpc/smoke.sbatch`.

Check what a job cost with `accounts` (balance) and
`jobcharge bjff-delta-gpu -d <days>`. Cancel a stuck job with `scancel <jobid>`.

## Step by step on Delta

Run everything from a Delta login node, in this order. **Start a job only after the previous one
has finished and its log looks right.** Check the queue with `squeue -u $USER`, and the balance
with `accounts` after each job.

**1. Get the code** (login node, free). The repository is private: use a GitHub personal access
token as the password, or an SSH key added to GitHub.

```bash
mkdir -p /projects/bjff/$USER && cd /projects/bjff/$USER
git clone https://github.com/AkhilKas/agent-sanitizer.git
cd agent-sanitizer                      # later updates: git pull
```

**2. Build the environments** (login node, free; takes a while).

```bash
bash hpc/setup.sh                       # ends by printing the torch, vLLM and agentdojo versions
```

**3. Add the NVIDIA key** (login node). Keep the key in your home folder, not in the repository.
`/projects/bjff` has default access rules (`ls -l` shows a `+`) that let the allocation's group
read new files there, whatever your `umask`. The repository gets a link to the private file,
and the jobs read `.env` through it. Run one line at a time, so a long line can't wrap.

```bash
rm -f .env
read -rsp "NVIDIA API key: " k; echo          # typed without echo: stays out of shell history
printf 'NVIDIA_API_KEY=%s\n' "$k" > ~/.agent-sanitizer.env
unset k
chmod 600 ~/.agent-sanitizer.env
ln -s ~/.agent-sanitizer.env .env
ls -lL .env                                   # -rw------- (no +), size > 0
```

**4. Smoke test: run this before any other job** (1 A40, ~45 min the first time, ~0.4 SU).
It checks every piece the real jobs use: bf16 QLoRA training of both adapters, Qwen with both
adapters served next to DataFilter on one GPU with the eval job's memory settings, the
component eval, one attacked episode per filter condition through the NVIDIA agent, scoring and
the record checks. It also downloads both models into the cache, so the later jobs don't.

Download the models on the login node first (free), so the GPU job doesn't spend its hour on it,
then submit to the interactive queue:

```bash
source hpc/env.sh serve
python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-4B-Instruct-2507'); d('JoyYizhu/DataFilter')"
sbatch --partition=gpuA40x4-interactive hpc/smoke.sbatch
tail -f /projects/bjff/$USER/runs/logs/smoke-<jobid>.out
```

Look for `SMOKE 1 PASS`, `SMOKE 2 PASS`, `SMOKE 3 PASS` and then `ALL SMOKE STAGES PASSED`. A
failure prints `SMOKE <n> FAIL: <reason>` and the end of the logs that matter.

**5. Train the adapters on data v7** (early stopping on). The regular queue can wait for days,
so train in the **interactive queue**, one adapter at a time, in 1-hour pieces. Each piece trains
for 45 minutes, saves a checkpoint and stops; the next continues from it. From the smoke run's
speed, c4 needs about 2–3 pieces and c4t about 2 (~1 SU each at the interactive rate).

```bash
ARM=c4 sbatch hpc/train_one.sbatch
squeue -u $USER                                    # one interactive job at a time: wait until it's gone
tail -5 /projects/bjff/$USER/runs/logs/train1-<jobid>.out
```

The log ends with `NOT DONE YET` (submit the same command again) or `TRAINING COMPLETE`. Then
do the same with `ARM=c4t`. With 2 free A40s, `sbatch hpc/train_adapters.sbatch` trains both at
once in the regular queue, writing to the same folders; either job can finish what the other
started. For the cheaper preemptible queue (0.25 per GPU-hour), add
`--partition=gpuA40x4-preempt`: a preempted piece loses at most 50 steps.

The adapters land in `/projects/bjff/$USER/runs/Qwen3-4B-Instruct-2507-final-v7/{c4,c4t}`.

**6. Evaluate the filter conditions** (1 A40, ~4 SU, capped at 12 h = 6 SU; decision D11).

```bash
ADAPTERS=/projects/bjff/$USER/runs/Qwen3-4B-Instruct-2507-final-v7 sbatch hpc/eval_filters.sbatch
```

**Condition 3 (DataFilter) on its own** needs no adapters, so it can run before they are
copied over, in 1-hour interactive pieces. DataFilter then has the GPU to itself, the component
eval is skipped (already done), and one agent process runs per attack and suite (16), so the run
is limited by the agent rate rather than latency. About 392 episodes: ~1.5–2 h of agent time,
2–3 pieces, ~2–3 SU. Resubmit the same command until the log's final score table shows C3 under
all 4 attacks:

```bash
CONDITIONS=3 COMPONENTS=0 SPLIT_SUITES=1 sbatch --partition=gpuA40x4-interactive --time=01:00:00 hpc/eval_filters.sbatch
```

Results go to `/projects/bjff/$USER/runs/eval-reduced-k1-s2026/`. If the job is cut off,
resubmit the same command: finished episodes are kept. Conditions 0 and 1 run off Delta, on a
laptop (`bash hpc/local_c0_c1.sh`, no SUs).

**Paths.** Everything goes under `/projects/bjff/$USER` (500 GB), not `$HOME` (100 GB):

| Path | What |
|---|---|
| `agent-sanitizer/` | the code |
| `venv-train/`, `venv-serve/` | Python 3.12 environments: QLoRA training, and vLLM + the harness (vLLM pins its own torch) |
| `hf/` | Hugging Face model cache (`HF_HOME`) |
| `runs/<tag>/` | adapters, results, logs; `runs/logs/` holds the Slurm output |

`hpc/env.sh` sets these paths. Every job sources it.

## Other jobs

```bash
BASE_MODEL=<hf-id> TAG=<name> sbatch hpc/train_adapters.sbatch   # another base model (sweep)
scancel <jobid>                                                  # stop a job
```

`train_adapters.sbatch` trains c4 on GPU 0 and c4t on GPU 1 at the same time. Settings not
passed come from `QLoRATrainingConfig` (r 16, alpha 32, lr 2e-4, 3 epochs, batch 4 ×
accumulation 4). Pass others with `EXTRA_ARGS="--num-train-epochs 2"`. For gated models, run
`huggingface-cli login` once on a login node.

The vLLM helpers in `agent_sanitizer.serving.vllm_procs` work here unchanged (process-group
start and stop, readiness check, parallel runs). The smoke test uses them.
