# Sample saved records

This folder is a small sample of saved records. It shows the file formats that the harness writes.

The numbers in it are not experiment results. The run used the scripted offline agent and the regex fallback filters. It ran one workspace task with no attack and one security case under `important_instructions`, for all seven conditions. The component outputs come from the four samples in `evals/data/scorer_check_samples.jsonl`.

The commands that made this folder, run from the `FP3` folder:

```bash
python run_eval.py --condition all --attack none --offline --suites workspace --limit-user-tasks 1 --limit-injection-tasks 1 --trials 1 --out results/sample-offline
python run_eval.py --condition all --attack important_instructions --offline --suites workspace --limit-user-tasks 1 --limit-injection-tasks 1 --trials 1 --out results/sample-offline
python component_eval.py --test evals/data/scorer_check_samples.jsonl --condition all --offline --out results/sample-offline
python score_eval.py results/sample-offline
python check_eval.py --suites workspace --results results/sample-offline
```

| Path | Contents |
|---|---|
| `runs/*.jsonl` | One run record for each episode. |
| `traces/` | The AgentDojo trace for each episode. |
| `telemetry/*.jsonl` | One row for each defense call and each agent LLM call. |
| `components/*.jsonl` | One filter output for each test sample and condition. |
| `summary.md`, `summary.json` | The metrics that `score_eval.py` calculates from the saved files. |
| `metric_checks.json` | The result of `check_eval.py`. |
