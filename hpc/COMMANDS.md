# NCSA Delta: command reference

Every Delta command used in this project, ready to copy. Each block says where to run it: on
your own computer, or on a Delta login node (after `ssh delta`). Replace `<jobid>` and other
`<...>` values. The step-by-step guide is in [README.md](README.md).

## 1. Logging in

On your own computer, once: add a short name for Delta to `~/.ssh/config`.

```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
cat >> ~/.ssh/config <<'EOF'

Host delta
  HostName login.delta.ncsa.illinois.edu
  User <your-delta-username>
EOF
chmod 600 ~/.ssh/config
```

On your own computer: log in.

```bash
ssh delta
```

On Delta, after every login: go to the project folder.

```bash
cd /projects/bjff/$USER/agent-sanitizer
```

## 2. One-time setup (Delta login node)

Allocation balance, storage limits and available software:

```bash
accounts
quota
module avail
```

Create an SSH key for GitHub. Share only the `.pub` half; it is added to the repository as a
read-only deploy key (GitHub: Settings → Deploy keys).

```bash
ssh-keygen -t ed25519 -f ~/.ssh/agent_sanitizer_deploy -N ""
cat ~/.ssh/agent_sanitizer_deploy.pub
```

Make git use that key for this repository:

```bash
cat >> ~/.ssh/config <<'EOF'

Host github-agent-sanitizer
  HostName github.com
  User git
  IdentityFile ~/.ssh/agent_sanitizer_deploy
  IdentitiesOnly yes
EOF
chmod 600 ~/.ssh/config
```

Download the repository into project storage:

```bash
mkdir -p /projects/bjff/$USER && cd /projects/bjff/$USER
git clone git@github-agent-sanitizer:AkhilKas/agent-sanitizer.git
cd agent-sanitizer
```

Build the two Python environments (`venv-train`, `venv-serve`); takes a while:

```bash
bash hpc/setup.sh
```

Add the NVIDIA API key. It lives in your home folder, because `/projects/bjff` lets the
allocation's group read new files. Run one line at a time; the key is typed without showing.

```bash
rm -f .env
read -rsp "NVIDIA API key: " k; echo
printf 'NVIDIA_API_KEY=%s\n' "$k" > ~/.agent-sanitizer.env
unset k
chmod 600 ~/.agent-sanitizer.env
ln -s ~/.agent-sanitizer.env .env
ls -lL .env
```

The last line should show `-rw-------` (no `+`) and a size above 0.

## 3. Before each job (Delta login node)

Get the latest code:

```bash
cd /projects/bjff/$USER/agent-sanitizer
git pull
```

Download the models on the login node (no SUs), so jobs don't spend GPU time on it:

```bash
source hpc/env.sh serve
python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-4B-Instruct-2507'); d('JoyYizhu/DataFilter')"
```

## 4. Submitting jobs (Delta login node)

Smoke test in the interactive queue (1-hour limit, one job per user); passed in 32 min, 0.53 SU:

```bash
sbatch --partition=gpuA40x4-interactive --mem=56g --cpus-per-task=8 --time=01:00:00 hpc/smoke.sbatch
```

The same in the regular A40 queue (cheaper per hour, but often full):

```bash
sbatch --mem=56g --cpus-per-task=8 --time=01:00:00 hpc/smoke.sbatch
```

Train one adapter in 1-hour interactive pieces; submit again until its log says
`TRAINING COMPLETE`, then do the same for `c4t`:

```bash
ARM=c4 sbatch hpc/train_one.sbatch
```

```bash
ARM=c4t sbatch hpc/train_one.sbatch
```

Condition 3 (DataFilter) agent episodes in 1-hour pieces; submit again until the log's score
table shows C3 under all 4 attacks:

```bash
CONDITIONS=3 COMPONENTS=0 SPLIT_SUITES=1 sbatch --partition=gpuA40x4-interactive --time=01:00:00 hpc/eval_filters.sbatch
```

The same on whichever of A40 or A100 frees up first. An A100 costs twice as much (2.0 SU per
hour against 1.0), so use this only when the A40 queue is slow. C3 alone fits the A100's 40 GB;
the full 5-condition run should stay on A40s.

```bash
CONDITIONS=3 COMPONENTS=0 SPLIT_SUITES=1 sbatch --partition=gpuA40x4-interactive,gpuA100x4-interactive --time=01:00:00 hpc/eval_filters.sbatch
```

Which GPU type each piece ran on:

```bash
sacct -j <jobid> --format=JobID,Partition,Elapsed,State
```

Cancel a job:

```bash
scancel <jobid>
```

## 5. Checking the queue (Delta login node)

Your jobs (`PD` waiting, `R` running, nothing listed means finished) and their planned start:

```bash
squeue -u $USER
squeue -u $USER --start
```

A job's priority, and the highest-priority jobs waiting in the interactive queue:

```bash
sprio -j <jobid>
sprio -p gpuA40x4-interactive | sort -k3 -nr | head -5
```

How many jobs are waiting in each queue, and how busy each partition is:

```bash
squeue -p gpuA40x4-interactive -t PD -h | wc -l
squeue -p gpuA40x4 -t PD -h | wc -l
sinfo -s
```

Full details of a job (requested resources, `billing`) and the allocation's fair-share standing:

```bash
scontrol show job <jobid>
sshare
```

## 6. Results and costs (Delta login node)

Follow a job's log live (Ctrl-C stops watching, not the job), or show its last 40 lines. Log
names: `smoke-<jobid>.out`, `train1-<jobid>.out` (training pieces), `eval-<jobid>.out`.

```bash
tail -f /projects/bjff/$USER/runs/logs/smoke-<jobid>.out
```

```bash
tail -40 /projects/bjff/$USER/runs/logs/smoke-<jobid>.out
```

Pass/fail lines of a smoke test, and the training speed it recorded:

```bash
grep -E "SMOKE [0-9]" /projects/bjff/$USER/runs/logs/smoke-<jobid>.out
grep -E '"(train_runtime|n_train|n_val)"' /projects/bjff/$USER/runs/smoke-<jobid>/adapters/*/run_info.json
```

How long a finished job ran, and the SUs charged over the last 7 days:

```bash
sacct -j <jobid> --format=JobID,Elapsed,State
jobcharge bjff-delta-gpu -d 7
```
