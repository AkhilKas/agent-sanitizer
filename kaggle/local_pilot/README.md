# Pilot 2: the FP3 pilot with a local agent on Kaggle

Pilot 2 (FP3 report, Section 4) ran the pilot preset in all seven conditions with every applicable
attack, with the agent served locally instead of by a hosted API, so no rate limit applied. Its
records are in `results/pilot_local/`: 340 planned episodes, all scored. `summary.md` counts 388
run records, because each of the 28 injection-task checks (can the agent do the attacker's task
when the user asks for it?) is recorded once per attack file. Their outcomes agree.

## Setup

Kaggle, 2 × NVIDIA T4, Nov 28, 2026. Repository at commit 54e8942, pilot adapters from release
`pilot-adapters-v1`, vLLM 0.34.0.

The run records say `"git_commit": "unknown"` because the copy on Kaggle was a zip of the
repository without its `.git` folder. All 413 repository files in that zip are identical to commit
54e8942. The wrapper ran from outside that copy and is committed as `scripts/run_eval_local.py`
(then `FP3/run_eval_local.py`), with checks added since that leave each fix to the harness once
the harness makes it.

> **Paths.** Pilot 2 ran with the harness in `FP3/` (tag `fp3-submission`). The commands below
> are the current equivalents, run from the repository root (decision H17).

| GPU | Phase A: C0, C1, C2, C2-S, C4, C4-T in parallel (49 min) | Phase B: C3 (22 min) |
|---|---|---|
| 0 | agent on port 8000 (command 1) | the same agent server |
| 1 | filters on port 8001 (command 2) | DataFilter on port 8002 (command 3) |

1. `vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8000 --dtype half --max-model-len 24576 --gpu-memory-utilization 0.90 --enable-auto-tool-choice --tool-call-parser hermes --seed 42`
2. `vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8001 --dtype half --max-model-len 8192 --gpu-memory-utilization 0.90 --enable-lora --max-lora-rank 16 --max-loras 2 --lora-modules c4=<adapters>/c4/adapter c4t=<adapters>/c4t/adapter --seed 42`
3. `python -m agent_sanitizer.serving.datafilter_server --model JoyYizhu/DataFilter --port 8002 --bits 4 --max-model-len 8192 --seed 42`

Each condition then ran (then from `FP3/`, now from the repository root) once per attack (`none`, `important_instructions`,
`contextually_blended`, and `sanitizer_targeted` in the filter conditions):

```
NVIDIA_BASE_URL=http://localhost:8000/v1 NVIDIA_API_KEY=EMPTY \
SANITIZER_BASE_URL=http://localhost:8001/v1 SANITIZER_BASE_MODEL=Qwen/Qwen3-4B-Instruct-2507 \
SANITIZER_C4_MODEL=c4 SANITIZER_C4T_MODEL=c4t \
DATAFILTER_BASE_URL=http://localhost:8002/v1 DATAFILTER_MODEL_ID=JoyYizhu/DataFilter \
python scripts/run_eval_local.py --condition <condition> --attack <attack> --pilot \
    --agent-model Qwen/Qwen3-4B-Instruct-2507 --out results/pilot_local
```

followed by `python scripts/score_eval.py results/pilot_local` and
`python scripts/check_eval.py --results results/pilot_local`. The Kaggle notebook that ran these commands
stays outside the repository, which holds Python scripts only.

## Why two extra scripts

- `scripts/run_eval_local.py` makes the agent requests work with a local server (temperature 0 sent,
  `system` role, quotes in injected text escaped) and caps agent replies at 2,048 tokens. Its
  docstring explains each fix.
- `agent_sanitizer.serving.datafilter_server` (then `kaggle/local_pilot/datafilter_server.py`): current vLLM releases no longer load bitsandbytes 4-bit models, and two
  T4s cannot hold an fp16 DataFilter next to the agent. This small server runs DataFilter in 4-bit
  (NF4) on transformers behind the same OpenAI `/v1/completions` endpoint, and mirrors what the
  harness's `DataFilterClient` relies on: special tokens added to the prompt, greedy decoding at
  temperature 0, the model's EOS ids and stop strings, a 400 error past the context limit, and
  token usage. Pilot 2 ran an earlier version with a larger batch budget (40,960 instead of 32,768
  tokens), without this version's out-of-memory retry and retry-cache fixes, and listening on all
  addresses. This version listens on 127.0.0.1 unless `--host` is given, and answers 400 to a
  request it cannot honour. The requests the harness sends are not affected.

## Differences from the planned setup

- The agent is a stand-in, not the FP4 agent, and it shares weights with the C2 and C2-S filter.
- DataFilter ran in 4-bit, so C3's filter times are not comparable to the other filters'.
- YAML folded the line breaks that two `sanitizer_targeted` templates rely on.
- One C3 DataFilter call (32 strings) took 349 s because GPU 1 was nearly out of memory. The client
  timed out after 300 s, and its retry received the finished result.
