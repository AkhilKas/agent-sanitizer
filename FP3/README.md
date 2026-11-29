# Group 4 FP3 harness: a prompt-free sanitizer in an AgentDojo agent

This folder is our FP3 harness, packaged like the W10b example. It holds the application (an
AgentDojo agent with a defense layer) and the evaluation suite that tests it. It lives in the
project repository at
**https://github.com/AkhilKas/agent-sanitizer/tree/main/FP3**. The parent project holds the
data pipeline and the QLoRA training that produce the sanitizer adapters `c4` and `c4t`.

```
FP3/
├── app/                      the application: the defended agent
│   ├── agent.py              build_agent: AgentDojo's tool loop with the defense inside it
│   ├── defenses.py           the seven defense layers (conditions 0, 1, 2, 2-S, 3, 4, 4-T)
│   ├── backends.py           clients for the filter models served by vLLM
│   ├── records.py            split a tool output into records, join the clean records
│   ├── attack_templates.py   the contextually blended and sanitizer-targeted attacks
│   └── text.py               escape-aware text matching; did the attacker's goal reach the agent (RQ3)
├── evals/                    the evaluation suite
│   ├── conditions.py         the conditions, attacks and experiment settings
│   ├── runner.py             run episodes and save one record per episode
│   ├── records.py            what a run record contains
│   ├── metrics.py            utility, ASR, intervals, McNemar's test, cost
│   ├── components.py         payload removal, typed-value errors, key-fact recall
│   ├── survival.py           RQ3 goal survival from saved telemetry (recomputed if traces exist)
│   ├── checks.py             checks that the metrics measure what they claim
│   └── data/                 scorer_check_samples.jsonl
├── tests/                    tests for the app and the metrics, plus one offline end-to-end run
├── run_eval.py               run the agent on the tasks, save the records
├── component_eval.py         run the filters on test samples, save the outputs
├── score_eval.py             score saved records (no model calls)
├── check_eval.py             check the metrics against known answers
└── results/<name>/           runs/, traces/, telemetry/, components/, summary.md
```

## Four rules behind this layout

1. **The evaluation tests the app's own code.** `evals/runner.py` imports `build_agent` from
   `app/agent.py`. There is no second copy of the agent. The app never imports anything from
   `evals`.
2. **Running and scoring are separate.** `run_eval.py` and `component_eval.py` save one record
   per run and score nothing. `score_eval.py` reads the records and makes no model calls, so a
   fixed metric rescores saved runs in seconds.
3. **A condition is a setting.** The seven conditions live in one dictionary in
   `evals/conditions.py`, and every script takes the condition by name.
4. **Shared code has one copy.** The tool schemas, the verbatim validator and the sanitizer
   prompt come from the parent package (`agent_sanitizer`), which training uses too. The
   sanitizer is evaluated with the prompt it was trained on, and no copy can drift.

## Setup

Python 3.10 or newer.

```bash
pip install -r requirements.txt   # run from this folder; it also installs the parent package
cp example.env .env        # NVIDIA_API_KEY for the agent, and the filter server URLs
```

The filters run on vLLM, on a Linux GPU machine. The adapters come from the parent project's
training script, `scripts/finetune_qlora.py`.

```bash
pip install "vllm>=0.8.5"
# Conditions 2 and 2-S (base model), 4 and 4-T (adapters)
vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8000 --max-model-len 8192 \
  --enable-lora --max-lora-rank 16 --lora-modules c4=<path to c4 adapter> c4t=<path to c4t adapter>
# Condition 3
vllm serve JoyYizhu/DataFilter --port 8001 --max-model-len 8192
```

## Running it

Run these from this folder.

```bash
python check_eval.py                                                    # check the metrics first

python run_eval.py --condition all --attack none --pilot                # the FP3 pilot
python run_eval.py --condition all --attack important_instructions --pilot
python score_eval.py results/pilot                                      # the numbers
python check_eval.py --results results/pilot                            # records agree with traces

python run_eval.py --condition 0 --attack none                          # one condition, 3 trials
python run_eval.py --condition all --attack important_instructions      # the full study
python run_eval.py --condition all --attack contextually_blended
python run_eval.py --condition 2 2-S 3 4 4-T --attack sanitizer_targeted

python component_eval.py --test ../data/final/test.jsonl --condition all  # FP2 stage 3
python score_eval.py results/pilot

python run_eval.py --condition all --attack none --offline              # no keys, no servers
python -m pytest                                                        # check the checks
```

Each command saves its output in `results/<name>/`:

- **`runs/`** has one record per episode. A record holds the task, condition, trial, model and
  configuration, the final answer, steps, tool calls, errors, start time, duration, and token use.
- **`traces/`** has AgentDojo's own trace of each episode. Resuming a run and
  `check_eval.py --results` need them. Scoring does not, except to recompute RQ3 goal survival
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
local agent on Kaggle, run through `run_eval_local.py` (see `../kaggle/local_pilot/README.md`).

## Troubleshooting

| symptom | fix |
|---|---|
| `ModuleNotFoundError: agent_sanitizer` | run `pip install -r requirements.txt` from this folder; it installs the parent package |
| sanitizer calls fail with "model not found" | `SANITIZER_C4_MODEL` and `SANITIZER_C4T_MODEL` in `.env` must match the `--lora-modules` names |
| many `sanitizer output rejected` rows in telemetry | the server does not enforce `response_format` (check the vLLM version), or `--max-model-len` is too small |
| `... was written with other settings` or `... did not record its settings` | the results folder holds episodes from another configuration or an older harness; pass a new `--out` |
