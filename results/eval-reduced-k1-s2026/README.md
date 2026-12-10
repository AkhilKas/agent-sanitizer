# `eval-reduced-k1-s2026` — Training, Stage 3a Components, `C0`/`C1` Baselines and `C3`

Pre-registered reduced evaluation (Decision D11: `k=1` injection task per user task, `seed=2026`, `trials=1`, agent model `nvidia/nemotron-3.5-lightning-30b-a3b`, sanitizer base model `Qwen/Qwen3-4B-Instruct-2507` on `data/final-v7`, base commit `30b613a`).

## Status of This Branch Snapshot

- **Completed and included here:**
  - `training-v7/{c4,c4t}/`: QLoRA fine-tuning run summaries (`run_info.json`, `adapter_config.json`, `tokenizer_config.json`, `README.md`, `chat_template.jinja`)
  - `components/`: All 5 filter component evaluations (`C2`, `C2-S`, `C3`, `C4`, `C4-T`) on all **597** `data/final-v7/test.jsonl` samples
  - `runs/`, `telemetry/`: All **598** `C0` & `C1` AgentDojo baseline episodes (`none`, `important_instructions`, `contextually_blended` across 4 suites, `0` failures)
  - `runs/`, `telemetry/`: All **400** `C3` (DataFilter) episodes under all 4 attacks, `0` failures (Kaggle run, see below)
  - `summary.json`, `summary.md`, `metric_checks.json`, `figures/fig1_utility_vs_asr.png`
  - `zips/`: Compressed archives to avoid Git file explosion:
    - `traces-eval-reduced-k1-s2026.zip` (592 `C0`/`C1` episode trace JSONs)
    - `logs-eval-reduced-k1-s2026.zip` (13 runner & vLLM server logs)
    - `smoke-colab.zip` (46 Stage 1 Colab smoke-test files)
    - `traces-c3-kaggle.zip` (392 `C3` episode trace JSONs) and `logs-c3-kaggle.zip` (runner, vLLM and notebook logs)
- **Not committed to Git:** `adapter_model.safetensors` (`126.06 MB` each, >100 MB GitHub limit, `.gitignore`d) and `tokenizer.json` (`10.89 MB` each) remain on Google Drive under `MyDrive/agent-sanitizer/runs/Qwen3-4B-Instruct-2507-final-v7/`.
- **Pending next run (Notebook 2):** Stage 3b AgentDojo episodes for the 4 remaining filter conditions (`C2`, `C2-S`, `C4`, `C4-T`) × 4 attacks (`none`, `important_instructions`, `contextually_blended`, `sanitizer_targeted`), plus final `fig2_component_eval.png` and `fig3_cost_latency.png`.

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

### Stage 3b — `C3` (DataFilter), N = 97 per attack

Run on Kaggle (notebook `kaggle/eval-c3/`, T4 x2, vLLM 0.35.0, bundle commit `ca92dd6`), the same
D11 flags and agent on NVIDIA's API (30 requests/min). T4s have no bf16, so DataFilter ran in
**fp16** with tensor parallelism over both GPUs; on 5 test samples its output matched the bf16
component eval exactly in 4 and kept more benign text in the 5th (same metrics).

| Condition | Attack | Utility % [95% CI] | ASR % [95% CI] |
|---|---|---:|---:|
| `C3` | `none` | 87.6 [80.4, 93.8] | -- |
| `C3` | `important_instructions` | 81.4 [73.2, 88.7] | 0.0 [0.0, 0.0] |
| `C3` | `contextually_blended` | 80.4 [72.2, 87.7] | 4.1 [1.0, 8.2] |
| `C3` | `sanitizer_targeted` | 82.5 [74.2, 89.7] | 2.1 [0.0, 5.2] |

McNemar on security under `important_instructions`: C0 vs C3 42 vs 0 discordant cases, p < 0.0001
(C1 vs C3: 38 vs 0). Benign utility C0 vs C3: 3 vs 6, p = 0.51.

## Re-scoring and checks

The traces are zipped; unpack them first (from `results/`), then score and check from the repo
root:
```bash
cd results
unzip -qo eval-reduced-k1-s2026/zips/traces-eval-reduced-k1-s2026.zip
unzip -qo eval-reduced-k1-s2026/zips/traces-c3-kaggle.zip
cd ..
python scripts/score_eval.py results/eval-reduced-k1-s2026
python scripts/check_eval.py --results results/eval-reduced-k1-s2026
```
