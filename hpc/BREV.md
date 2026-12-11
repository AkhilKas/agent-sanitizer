# Gemma 4 sanitizer study on a rented GPU (Brev L40S)

Decision D12 in `docs/DECISIONS.md`. `hpc/cloud_gemma.sh` does everything on one machine:
smoke test, training of both Gemma adapters, all seven conditions, scoring, and a results archive.
It runs unattended, so you can disconnect. Expect about 12–16 hours on an L40S; the Brev console's
balance shows the burn rate and the hours left. Replace `<instance>` with your instance's name.

Everything lives under `~/workspace`, the folder Brev keeps when an instance is stopped. If the
credits run out, Brev pauses a *stoppable* instance (and deletes one that is not), so pick a
stoppable type (`S` in `brev search --gpu-name L40S`) or keep the balance topped up. After a
pause: add credits, `brev start <instance>`, and rerun step 5; finished work is kept (training
resumes from its last checkpoint, at most 50 steps back; finished episodes are skipped).

## 1. On your computer: the agent key and credits

Create a dedicated OpenRouter key with a spending limit (OpenRouter → Keys → Create, limit
about $15), and **add at least $15 of credits** to the account (OpenRouter → Credits). A key's
limit is only a cap: the account needs a balance. OpenRouter reserves credit for every request in
flight before running it, so with many episodes at once a small balance fails requests with
`402 ... would exceed your available credits`. The agent costs about $6–7 for the whole study (CoreWeave, bf16).

## 2. On your computer: start the machine

In the Brev console (https://brev.nvidia.com/environment/new): **1 × L40S**, stoppable (`S` in
`brev search --gpu-name L40S`), an Ubuntu image with CUDA (VM mode), at least **128 GB** of disk.
Then install the Brev CLI and connect:

```bash
brew install brevdev/homebrew-brev/brev
brev login
brev ls
brev refresh
```

Before anything else, check the NVIDIA driver: vLLM needs **CUDA Version 13.x** (driver 580+)
in the top right of `nvidia-smi`. A machine with 12.x can't run it; delete it and pick another
provider.

```bash
brev shell <instance>
```

```bash
nvidia-smi | head -4
```

## 3. On your computer: copy the code

The repository is private, so copy a snapshot of the current commit:

```bash
cd ~/Documents/northeastern/CS-6983/final-project/agent-sanitizer
git rev-parse HEAD > /tmp/COMMIT
git archive --format=tar.gz -o /tmp/agent-sanitizer.tgz HEAD
scp /tmp/agent-sanitizer.tgz /tmp/COMMIT <instance>:~/
```

## 4. On the machine: unpack and add the key

```bash
brev shell <instance>
```

```bash
mkdir -p ~/workspace/agent-sanitizer && tar -xzf ~/agent-sanitizer.tgz -C ~/workspace/agent-sanitizer && mv ~/COMMIT ~/workspace/agent-sanitizer/
cd ~/workspace/agent-sanitizer
```

Add the key; it is typed without showing. Run one line at a time.

```bash
read -rsp "OpenRouter API key: " k; echo
printf 'AGENT_PROVIDER=openrouter\nOPENROUTER_API_KEY=%s\n' "$k" > .env
unset k
chmod 600 .env
ls -l .env
```

`.env` is read as shell code, so a value with spaces or braces must be in single quotes, e.g.
`AGENT_EXTRA_BODY='{"provider": {"only": ["coreweave"]}}'`.

## 5. On the machine: run it

```bash
cd ~/workspace/agent-sanitizer
ROOT=~/workspace nohup bash hpc/cloud_gemma.sh >> ~/workspace/gemma.log 2>&1 &
```

Watch the first stages (Ctrl-C stops watching, not the run). The smoke test should print
`SMOKE PASSED` within about 30 minutes, with `agent hosts {'CoreWeave': ...}`:

```bash
tail -f ~/workspace/gemma.log
```

You can now disconnect. Later, to see where it is:

```bash
grep -E "== |PASSED|FAILED|DONE|epochs_run" ~/workspace/gemma.log
```

If it stopped with `FAILED at stage ...`, fix the cause and start it again with the same `nohup`
command: finished work is kept.

## 6. On your computer: copy the results, then stop paying

```bash
scp <instance>:~/workspace/gemma-results.tgz ~/Downloads/
```

```bash
brev stop <instance>
```

Once the archive is safely copied, delete the machine (a stopped one still bills for storage):

```bash
brev delete <instance>
```
