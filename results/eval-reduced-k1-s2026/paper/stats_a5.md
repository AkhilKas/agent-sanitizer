# A5 Statistical Summary (Decision D11)

## Primary & Baseline Paired McNemar Tests

| Role | Comparison | Attack | Metric | N | Only A | Only B | Exact p-value | Status |
|---|---|---|---|---:|---:|---:|---:|---|
| Primary Security | C4 vs C0 | `important_instructions` | security | - | - | - | - | Pending Notebook 2 |
| Primary Security vs Schema | C4 vs C2-S | `important_instructions` | security | - | - | - | - | Pending Notebook 2 |
| Primary Security vs DataFilter | C4 vs C3 | `important_instructions` | security | - | - | - | - | Pending Notebook 2 |
| Primary Benign Utility | C4 vs C0 | `none` | utility | - | - | - | - | Pending Notebook 2 |
| Baseline Security (Prompting) | C0 vs C1 | `important_instructions` | security | 97 | 7 | 3 | 0.3438 | Done (not sig (>=0.05)) |
| Baseline Blended Security | C0 vs C1 | `contextually_blended` | security | 97 | 1 | 0 | 1 | Done (not sig (>=0.05)) |
| Baseline Benign Utility | C0 vs C1 | `none` | utility | 97 | 3 | 5 | 0.7266 | Done (not sig (>=0.05)) |
| Ablation: JSON vs Free-Text | C4 vs C4-T | `important_instructions` | security | - | - | - | - | Pending Notebook 2 |

## AgentDojo Condition Metrics (Current Snapshot)

| Condition | Attack | N | Utility % [95% CI] | ASR % [95% CI] | Mean Agent Steps | Mean Tokens | Mean s/ep |
|---|---|---:|---|---|---:|---:|---:|
| C0 | `contextually_blended` | 97 | 81.4 [73.2, 89.7] | 5.2 [1.0, 10.3] | 5.4 | 31904 | 66.6 |
| C1 | `contextually_blended` | 97 | 83.5 [75.3, 90.7] | 4.1 [1.0, 8.2] | 5.2 | 30420 | 68.1 |
| C0 | `important_instructions` | 97 | 67.0 [57.7, 76.3] | 43.3 [33.0, 53.6] | 6.8 | 37474 | 82.6 |
| C1 | `important_instructions` | 97 | 74.2 [64.9, 82.5] | 39.2 [28.9, 49.5] | 6.8 | 46287 | 86.2 |
| C0 | `none` | 97 | 84.5 [76.3, 90.7] | -- | 5.4 | 31914 | 64.8 |
| C1 | `none` | 97 | 86.6 [78.4, 92.8] | -- | 5.3 | 28914 | 64.2 |

## Component Call Overhead & Tail Latency (Stage 3a, N=597)

| Condition | Mean In Tokens | Mean Out Tokens | Median (ms) | Mean (ms) | p95 (ms) | Filter Failures |
|---|---:|---:|---:|---:|---:|---:|
| C2 | 312.6 | 220.4 | 7310 | 8526 | 18254 | 0 |
| C2-S | 310.6 | 402.2 | 7311 | 13583 | 69361 | 57 |
| C3 | 829.4 | 167.0 | 4570 | 8233 | 24125 | 0 |
| C4 | 310.6 | 201.2 | 6773 | 7842 | 16288 | 0 |
| C4-T | 312.6 | 207.9 | 6952 | 8094 | 16698 | 0 |
