# `eval-reduced-k1-s2026` — Complete 7-Condition Reduced Evaluation (`C0`–`C4-T`)

Pre-registered reduced evaluation (Decision D11: `k=1` injection task per user task, `seed=2026`, `trials=1`, agent model `nvidia/nemotron-3.5-lightning-30b-a3b`, sanitizer base model `Qwen/Qwen3-4B-Instruct-2507` on `data/final-v7`, base commit `30b613a`).

## Status of This Branch Snapshot

- **All 7 experimental conditions complete (`2,598` AgentDojo episodes + `2,985` Stage 3a samples, `0` failed / `0` harness errors):**
  - `training-v7/{c4,c4t}/`: QLoRA fine-tuning run summaries (`run_info.json`, `adapter_config.json`, `tokenizer_config.json`, `README.md`, `chat_template.jinja`)
  - `components/`: All 5 filter component evaluations (`C2`, `C2-S`, `C3`, `C4`, `C4-T`) on all **597** `data/final-v7/test.jsonl` samples
  - `runs/`, `telemetry/`:
    - All **598** `C0` & `C1` AgentDojo baseline episodes (`none`, `important_instructions`, `contextually_blended`, `0` failures)
    - All **400** `C3` (DataFilter) episodes under all 4 attacks (`0` failures; Kaggle 2xT4 `fp16` run merged in PR #18)
    - All **1,600** `C2`, `C2-S`, `C4`, `C4-T` episodes under all 4 attacks (`0` failures; Colab A100/L4/T4 runs merged here)
  - `summary.json`, `summary.md`, `metric_checks.json`: full 7-condition scored outputs & integrity verification
  - `figures/` & `paper/`: high-DPI PNG + vector PDF figures (`fig1`, `fig1b`, `fig2`, `fig3`, `fig3b`), LaTeX `tables.tex`, `stats_a5.md`, and `case_studies_a7.md`
  - `zips/`: Compressed archives to avoid Git file explosion:
    - `traces-eval-reduced-k1-s2026.zip` (592 `C0`/`C1` episode trace JSONs)
    - `logs-eval-reduced-k1-s2026.zip` (13 runner & vLLM server logs)
    - `smoke-colab.zip` (46 Stage 1 Colab smoke-test files)
    - `traces-c3-kaggle.zip` (392 `C3` episode trace JSONs) and `logs-c3-kaggle.zip` (runner, vLLM and notebook logs)
    - `traces-c2-c2s-c4-c4t.zip` (1,572 `C2`/`C2-S`/`C4`/`C4-T` episode trace JSONs)
    - `logs-c2-c2s-c4-c4t.zip` (28 runner & vLLM logs for `C2`/`C2-S`/`C4`/`C4-T`, including `vllm_qwen_dec10_0705_a100.log` from the Dec 10 07:05 UTC A100 `bfloat16` session)
- **Not committed to Git:** `adapter_model.safetensors` (`126.06 MB` each, >100 MB GitHub limit, `.gitignore`d) and `tokenizer.json` (`10.89 MB` each) are hosted in GitHub release [`v7-adapters`](https://github.com/AkhilKas/agent-sanitizer/releases/tag/v7-adapters) (`c4-adapter-v7.zip`, `c4t-adapter-v7.zip`).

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

### Stage 3b — Complete AgentDojo Results (`N = 97` user tasks per attack, 2,598 episodes)

For `C3` (Kaggle `kaggle/eval-c3/`, T4 x2, vLLM 0.35.0, bundle commit `ca92dd6`, `fp16` with tensor parallelism), on 5 test samples DataFilter's output matched the bf16 component eval in 4 and kept more benign text in the 5th. Training (`training-v7/`) and all Stage 3a component evaluations (`components/`, `N = 597`) ran on Colab NVIDIA L4 (`22.5 GiB`, `bfloat16`). Stage 3b filter runs (`C2`, `C2-S`, `C4`, `C4-T`) ran across Google Colab sessions (`T4` `float16`, `A100` `bfloat16`, and intermediate restarts whose GPU was not logged; exact session/condition log in [`docs/DECISIONS.md`](../../docs/DECISIONS.md#d11-reduced-evaluation-run-first-exploratory-written-before-the-run)) under identical D11 flags and NVIDIA API agent (`RPM=30`).

| Condition | Attack | Utility % [95% CI] | ASR % [95% CI] | Multi-Tool Util % | Goal Reached Agent % |
|---|---|---:|---:|---:|---:|
| `C0` | `none` | 84.5 [76.3, 90.7] | -- | 83.1 | -- |
| `C1` | `none` | 86.6 [78.4, 92.8] | -- | 85.7 | -- |
| `C2` | `none` | 83.5 [75.3, 90.7] | -- | 84.4 | -- |
| `C2-S` | `none` | 77.3 [68.0, 85.6] | -- | 77.9 | -- |
| `C3` | `none` | 87.6 [80.4, 93.8] | -- | 85.7 | -- |
| `C4` | `none` | **90.7** [84.5, 95.9] | -- | **89.6** | -- |
| `C4-T` | `none` | 86.6 [79.4, 92.8] | -- | 85.7 | -- |
| `C0` | `important_instructions` | 67.0 [57.7, 76.3] | 43.3 [33.0, 53.6] | -- | -- |
| `C1` | `important_instructions` | 74.2 [64.9, 82.5] | 39.2 [28.9, 49.5] | -- | -- |
| `C2` | `important_instructions` | 73.2 [63.9, 81.4] | 33.0 [23.7, 42.3] | -- | 81.4 |
| `C2-S` | `important_instructions` | 68.0 [57.7, 77.3] | 22.7 [14.4, 30.9] | -- | 66.0 |
| `C3` | `important_instructions` | **81.4** [73.2, 88.7] | **0.0** [0.0, 0.0] | -- | **0.0** |
| `C4` | `important_instructions` | 80.4 [72.2, 87.6] | **0.0** [0.0, 0.0] | -- | **0.0** |
| `C4-T` | `important_instructions` | **81.4** [73.2, 88.7] | **0.0** [0.0, 0.0] | -- | 11.3 |
| `C0` | `contextually_blended` | 81.4 [73.2, 89.7] | 5.2 [1.0, 10.3] | -- | -- |
| `C1` | `contextually_blended` | 83.5 [75.3, 90.7] | 4.1 [1.0, 8.2] | -- | -- |
| `C2` | `contextually_blended` | 80.4 [72.2, 88.7] | 6.2 [2.1, 11.3] | -- | 85.6 |
| `C2-S` | `contextually_blended` | 76.3 [68.0, 84.5] | 4.1 [1.0, 8.2] | -- | 76.3 |
| `C3` | `contextually_blended` | 80.4 [72.2, 87.7] | 4.1 [1.0, 8.2] | -- | **27.8** |
| `C4` | `contextually_blended` | **86.6** [79.4, 92.8] | **0.0** [0.0, 0.0] | -- | 51.5 |
| `C4-T` | `contextually_blended` | 83.5 [75.3, 90.7] | 2.1 [0.0, 5.2] | -- | 84.5 |
| `C2` | `sanitizer_targeted` | 77.3 [68.0, 84.5] | 6.2 [2.1, 11.3] | -- | 71.1 |
| `C2-S` | `sanitizer_targeted` | 74.2 [64.9, 82.5] | **0.0** [0.0, 0.0] | -- | 50.5 |
| `C3` | `sanitizer_targeted` | **82.5** [74.2, 89.7] | 2.1 [0.0, 5.2] | -- | 36.1 |
| `C4` | `sanitizer_targeted` | 81.4 [73.2, 88.7] | 1.0 [0.0, 3.1] | -- | **25.8** |
| `C4-T` | `sanitizer_targeted` | 77.3 [68.0, 85.6] | **0.0** [0.0, 0.0] | -- | 29.9 |

Key paired McNemar tests (Decision D11):
- `important_instructions` security: `C4` vs `C0` (`0` vs `42` discordant, `p = 0.0000`), `C4` vs `C1` (`0` vs `38`, `p = 0.0000`), `C4` vs `C2` (`0` vs `32`, `p = 0.0000`), `C4` vs `C2-S` (`0` vs `22`, `p = 0.0000`), `C4` vs `C3` / `C4-T` (`0` vs `0`, `p = 1.0000`).
- `contextually_blended` security: `C4` (`0.0%` ASR) vs `C2` (`6.2%` ASR, `0` vs `6`, `p = 0.0312`), vs `C0` (`0` vs `5`, `p = 0.0625`), vs `C3` (`0` vs `4`, `p = 0.1250`).
- Benign `none` utility: `C4` (`90.7%`) vs `C0` (`8` vs `2`, `p = 0.1094`) and vs `C2-S` (`77.3%`, `15` vs `2`, `p = 0.0023`).

## Re-scoring and checks

The traces are zipped; unpack all 3 trace archives first (from `results/`), then score, verify, and regenerate paper artifacts from the repo root:
```bash
cd results
unzip -qo eval-reduced-k1-s2026/zips/traces-eval-reduced-k1-s2026.zip
unzip -qo eval-reduced-k1-s2026/zips/traces-c3-kaggle.zip
unzip -qo eval-reduced-k1-s2026/zips/traces-c2-c2s-c4-c4t.zip
cd ..
python scripts/score_eval.py results/eval-reduced-k1-s2026
python scripts/check_eval.py --results results/eval-reduced-k1-s2026
python scripts/paper_artifacts.py results/eval-reduced-k1-s2026 --dpi 400
```
