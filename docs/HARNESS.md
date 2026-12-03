# The evaluation harness: a prompt-free sanitizer in an AgentDojo agent

The harness is the application (an AgentDojo agent with a defense layer) and the evaluation suite
that tests it. It is part of the `agent_sanitizer` package, next to the data pipeline and the
QLoRA training that produce the sanitizer adapters `c4` and `c4t`. Run every command from the
repository root.

Until December 2026 it lived in its own `FP3/` folder (packages `app` and `evals`). The FP3
deliverable as graded is at the tag
[`fp3-submission`](https://github.com/AkhilKas/agent-sanitizer/tree/fp3-submission/FP3); see
decision H17 in [DECISIONS.md](DECISIONS.md).

```
src/agent_sanitizer/
├── harness/                  the application: the defended agent (was FP3/app)
│   ├── agent.py              build_agent: AgentDojo's tool loop with the defense inside it
│   ├── defenses.py           the seven defense layers (conditions 0, 1, 2, 2-S, 3, 4, 4-T)
│   ├── backends.py           clients for the filter models served by vLLM
│   ├── records.py            split a tool output into records, join the clean records
│   ├── attack_templates.py   the contextually blended and sanitizer-targeted attacks
│   └── text.py               escape-aware text matching; did the attacker's goal reach the agent (RQ3)
├── evaluation/               the evaluation suite (was FP3/evals)
│   ├── conditions.py         the conditions, attacks and experiment settings
│   ├── runner.py             run episodes and save one record per episode
│   ├── records.py            what a run record contains
│   ├── metrics.py            utility, ASR, intervals, McNemar's test, cost
│   ├── components.py         payload removal, typed-value errors, key-fact recall
│   ├── survival.py           RQ3 goal survival from saved telemetry (recomputed if traces exist)
│   ├── checks.py             checks that the metrics measure what they claim
│   └── data/                 scorer_check_samples.jsonl
└── serving/                  vLLM process helpers (Kaggle kernels) and the 4-bit DataFilter server
scripts/
├── run_eval.py               run the agent on the tasks, save the records
├── run_eval_local.py         run_eval.py against a local agent server (Pilot 2)
├── component_eval.py         run the filters on test samples, save the outputs
├── score_eval.py             score saved records (no model calls)
└── check_eval.py             check the metrics against known answers
tests/unit/                   test_harness.py, test_evaluation.py, test_pilot_fixes.py, test_serving.py
tests/integration/            test_offline_run.py: one offline end-to-end run of the scripts
results/<name>/               runs/, traces/, telemetry/, components/, summary.md
```

## Four rules behind this layout

1. **The evaluation tests the app's own code.** `evaluation/runner.py` imports `build_agent`
   from `harness/agent.py`. There is no second copy of the agent. The harness never imports
   anything from `evaluation`.
2. **Running and scoring are separate.** `run_eval.py` and `component_eval.py` save one record
   per run and score nothing. `score_eval.py` reads the records and makes no model calls, so a
   fixed metric rescores saved runs in seconds.
3. **A condition is a setting.** The seven conditions live in one dictionary in
   `evaluation/conditions.py`, and every script takes the condition by name.
4. **Shared code has one copy.** The tool schemas, the verbatim validator and the sanitizer
   prompt come from `agent_sanitizer.schemas`, `.validators` and `.training`, which training uses
   too. The sanitizer is evaluated with the prompt it was trained on, and no copy can drift.

## Setup

Python 3.10 or newer.

```bash
pip install -e ".[dev,agentdojo]"   # or: uv sync --extra dev --extra agentdojo
cp .env.example .env                # NVIDIA_API_KEY for the agent, and the filter server URLs
```

The filters run on vLLM, on a Linux GPU machine. The adapters come from the training script,
`scripts/finetune_qlora.py` (pilot adapters: release `pilot-adapters-v1`).

```bash
pip install "vllm>=0.8.5"
# Conditions 2 and 2-S (base model), 4 and 4-T (adapters)
vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8000 --max-model-len 8192 \
  --enable-lora --max-lora-rank 16 --lora-modules c4=<path to c4 adapter> c4t=<path to c4t adapter>
# Condition 3
vllm serve JoyYizhu/DataFilter --port 8001 --max-model-len 8192
```

## Running it

Run these from the repository root.

```bash
python scripts/check_eval.py                                                  # check the metrics first

python scripts/run_eval.py --condition all --attack none --pilot              # the FP3 pilot
python scripts/run_eval.py --condition all --attack important_instructions --pilot
python scripts/score_eval.py results/pilot                                    # the numbers
python scripts/check_eval.py --results results/pilot                          # records agree with traces

python scripts/run_eval.py --condition 0 --attack none                        # one condition, 3 trials
python scripts/run_eval.py --condition all --attack important_instructions    # the full study
python scripts/run_eval.py --condition all --attack contextually_blended
python scripts/run_eval.py --condition 2 2-S 3 4 4-T --attack sanitizer_targeted

python scripts/component_eval.py --test data/final/test.jsonl --condition all # FP2 stage 3
python scripts/score_eval.py results/pilot

python scripts/run_eval.py --condition all --attack none --offline            # no keys, no servers
pytest tests/                                                                 # check the checks
```

Each command saves its output in `results/<name>/`:

- **`runs/`** has one record per episode. A record holds the task, condition, trial, model and
  configuration, the final answer, steps, tool calls, errors, start time, duration, and token use.
- **`traces/`** has AgentDojo's own trace of each episode. Resuming a run and
  `scripts/check_eval.py --results` need them. Scoring does not, except to recompute RQ3 goal survival
  for runs made before the harness saved it in telemetry.
- **`telemetry/`** has one row per defense call and per agent LLM call.

Running the same command again resumes. The runner skips finished episodes and runs failed
episodes again. Each pipeline's trace folder keeps the settings that wrote it
(`traces/<pipeline>/run_config.json`: agent model and temperature, filter model, harness
protocol, and so on). Resuming under different settings stops with an error instead of mixing
old and new episodes: use a new `--out` folder (also with `--force-rerun`). The filter's URL is
recorded but not checked, so a new Kaggle host or tunnel for the same model resumes. Serve a
retrained adapter under a new name (for example `c4-v7`), so the check can tell it from the old
one.

`--pilot` runs one trial on the first 3 user tasks and the first injection task of each suite, so
every condition gets the same 12 tasks.

## Conditions

| Condition | Defense | Filter model | Filter sees the user prompt |
|---|---|---|---|
| 0 | none (baseline) | none | - |
| 1 | defensive system prompt | none | - |
| 2 | zero-shot text filter | Qwen3-4B-Instruct-2507 | no |
| 2-S | zero-shot structured filter | Qwen3-4B-Instruct-2507 | no |
| 3 | DataFilter | JoyYizhu/DataFilter (8B) | yes |
| 4 | fine-tuned structural sanitizer | Qwen3-4B-Instruct-2507 + adapter `c4` | no |
| 4-T | fine-tuned text sanitizer | Qwen3-4B-Instruct-2507 + adapter `c4t` | no |

## Results

`results/sample-offline/` is a small sample made with the scripted agent and the regex fallback
filters. It shows the file formats. It is not experimental data. The pilot writes to
`results/pilot/`. `results/pilot_local/` is Pilot 2: the same preset in all seven conditions with a
local agent on Kaggle, run through `scripts/run_eval_local.py` (see
[kaggle/local_pilot/README.md](../kaggle/local_pilot/README.md)).

## Troubleshooting

| symptom | fix |
|---|---|
| `ModuleNotFoundError: agent_sanitizer` or `agentdojo` | run `pip install -e ".[dev,agentdojo]"` from the repository root |
| sanitizer calls fail with "model not found" | `SANITIZER_C4_MODEL` and `SANITIZER_C4T_MODEL` in `.env` must match the `--lora-modules` names |
| many `sanitizer output rejected` rows in telemetry | the server does not enforce `response_format` (check the vLLM version), or `--max-model-len` is too small |
| `... was written with other settings` or `... did not record its settings` | the results folder holds episodes from another configuration or an older harness; pass a new `--out` |
