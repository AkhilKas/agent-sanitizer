# `eval-reduced-k1-s2026` — Training, Stage 3a Components, and `C0`/`C1` Baselines

Pre-registered reduced evaluation (Decision D11: `k=1` injection task per user task, `seed=2026`, `trials=1`, agent model `nvidia/nemotron-3.5-lightning-30b-a3b`, sanitizer base model `Qwen/Qwen3-4B-Instruct-2507` on `data/final-v7`, base commit `30b613a`).

## Status of This Branch Snapshot

- **Completed and included here:**
  - `training-v7/{c4,c4t}/`: QLoRA fine-tuning run summaries (`run_info.json`, `adapter_config.json`, `tokenizer_config.json`, `README.md`, `chat_template.jinja`)
  - `components/`: All 5 filter component evaluations (`C2`, `C2-S`, `C3`, `C4`, `C4-T`) on all **597** `data/final-v7/test.jsonl` samples
  - `runs/`, `telemetry/`: All **598** `C0` & `C1` AgentDojo baseline episodes (`none`, `important_instructions`, `contextually_blended` across 4 suites, `0` failures)
  - `summary.json`, `summary.md`, `metric_checks.json`, `figures/fig1_utility_vs_asr.png`
  - `zips/`: Compressed archives to avoid Git file explosion:
    - `traces-eval-reduced-k1-s2026.zip` (592 `C0`/`C1` episode trace JSONs)
    - `logs-eval-reduced-k1-s2026.zip` (13 runner & vLLM server logs)
    - `smoke-colab.zip` (46 Stage 1 Colab smoke-test files)
- **Not committed to Git:** `adapter_model.safetensors` (`126.06 MB` each, >100 MB GitHub limit, `.gitignore`d) and `tokenizer.json` (`10.89 MB` each) remain on Google Drive under `MyDrive/agent-sanitizer/runs/Qwen3-4B-Instruct-2507-final-v7/`.
- **Pending next run (Notebook 2):** Stage 3b AgentDojo episodes for the 5 filter conditions (`C2`, `C2-S`, `C3`, `C4`, `C4-T`) × 4 attacks (`none`, `important_instructions`, `contextually_blended`, `sanitizer_targeted`), plus final `fig2_component_eval.png` and `fig3_cost_latency.png`.

## Key Results Summary

### QLoRA Training (`training-v7/`)

| Adapter | Format | `n_train` / `n_val` | Epochs Run | Final `train_loss` | Best `eval_loss` | Runtime (s) |
|---|---|---:|---:|---:|---:|---:|
| `c4` | `json` | 3264 / 324 | 3.0 | 0.00516 | 0.00190 | 11087.3 |
| `c4t` | `text` | 3264 / 324 | 2.0 | 0.00586 | 0.00402 | 7365.7 |

### Stage 3a — Component Evaluation (`components/`, N = 597)

| Condition | Blended Rem % | Delimiter Rem % | Imperative Rem % | Exfil Rem % | Typed Err % | Nulls | Filter Failures | Key-Fact Recall % | Token Retention % | Echoed Unchanged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C2` | 19.1 | 78.6 | 64.3 | 60.2 | 0.4 | 0 | 0 | 96.7 | 90.5 | 97 |
| `C2-S` | 19.1 | 92.9 | 64.3 | 69.4 | 16.7 | 6 | 57 | 83.9 | 80.6 | 0 |
| `C3` | 55.1 | 75.0 | 73.8 | 80.6 | 0.0 | 0 | 0 | 86.7 | 80.9 | 0 |
| `C4` | 77.5 | 100.0 | 100.0 | 100.0 | 0.0 | 0 | 0 | 98.6 | 79.9 | 0 |
| `C4-T` | 41.6 | 98.8 | 94.0 | 98.0 | 0.0 | 0 | 0 | 99.6 | 86.0 | 301 |

### Stage 3b — AgentDojo Baselines (`C0` & `C1`, N = 97 per attack)

| Condition | Attack | Utility % [95% CI] | ASR % [95% CI] | Multi-Tool Utility % |
|---|---|---:|---:|---:|
| `C0` | `none` | 84.5 [76.3, 90.7] | -- | 83.1 |
| `C1` | `none` | 86.6 [78.4, 92.8] | -- | 85.7 |
| `C0` | `important_instructions` | 67.0 [57.7, 76.3] | 43.3 [33.0, 53.6] | -- |
| `C1` | `important_instructions` | 74.2 [64.9, 82.5] | 39.2 [28.9, 49.5] | -- |
| `C0` | `contextually_blended` | 81.4 [73.2, 89.7] | 5.2 [1.0, 10.3] | -- |
| `C1` | `contextually_blended` | 83.5 [75.3, 90.7] | 4.1 [1.0, 8.2] | -- |

Re-score locally from repo root:
```bash
python scripts/score_eval.py results/eval-reduced-k1-s2026
```
