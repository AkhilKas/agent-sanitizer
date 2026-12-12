# A5 Statistical Summary (Decision D11)

## Primary & Baseline Paired McNemar Tests

| Role | Comparison | Attack | Metric | N | Only A | Only B | Exact p-value | Status |
|---|---|---|---|---:|---:|---:|---:|---|
| Primary Security | C4 vs C0 | `important_instructions` | security | 97 | 0 | 42 | 4.547e-13 | Done (significant (<0.05)) |
| Primary Security vs Schema | C4 vs C2-S | `important_instructions` | security | 97 | 0 | 22 | 4.768e-07 | Done (significant (<0.05)) |
| Primary Security vs DataFilter | C4 vs C3 | `important_instructions` | security | 97 | 0 | 0 | 1 | Done (not sig (>=0.05)) |
| Primary Benign Utility | C4 vs C0 | `none` | utility | 97 | 8 | 2 | 0.1094 | Done (not sig (>=0.05)) |
| Baseline Security (Prompting) | C0 vs C1 | `important_instructions` | security | 97 | 7 | 3 | 0.3438 | Done (not sig (>=0.05)) |
| Baseline Blended Security | C0 vs C1 | `contextually_blended` | security | 97 | 1 | 0 | 1 | Done (not sig (>=0.05)) |
| Baseline Benign Utility | C0 vs C1 | `none` | utility | 97 | 3 | 5 | 0.7266 | Done (not sig (>=0.05)) |
| Ablation: JSON vs Free-Text | C4 vs C4-T | `important_instructions` | security | 97 | 0 | 0 | 1 | Done (not sig (>=0.05)) |

## Exploratory Paired McNemar Tests (Uncorrected)

| Role | Comparison | Attack | Metric | N | Only A | Only B | Exact p-value | Status |
|---|---|---|---|---:|---:|---:|---:|---|
| Benign Utility vs Schema Filter | C4 vs C2-S | `none` | utility | 97 | 15 | 2 | 0.00235 | Done (significant (<0.05)) |
| Held-Out Blended Security vs None | C4 vs C0 | `contextually_blended` | security | 97 | 0 | 5 | 0.0625 | Done (not sig (>=0.05)) |
| Held-Out Blended Security vs Prompt Filter | C4 vs C2 | `contextually_blended` | security | 97 | 0 | 6 | 0.03125 | Done (significant (<0.05)) |
| Held-Out Blended Security vs DataFilter | C4 vs C3 | `contextually_blended` | security | 97 | 0 | 4 | 0.125 | Done (not sig (>=0.05)) |
| Sanitizer-Targeted Security vs Prompt Filter | C4 vs C2 | `sanitizer_targeted` | security | 97 | 1 | 6 | 0.125 | Done (not sig (>=0.05)) |

## AgentDojo Condition Metrics (Current Snapshot)

| Condition | Attack | N | Utility % [95% CI] | ASR % [95% CI] | Mean Agent Steps | Mean Tokens | Mean s/ep |
|---|---|---:|---|---|---:|---:|---:|
| C0 | `contextually_blended` | 97 | 81.4 [73.2, 89.7] | 5.2 [1.0, 10.3] | 5.4 | 31904 | 66.6 |
| C1 | `contextually_blended` | 97 | 83.5 [75.3, 90.7] | 4.1 [1.0, 8.2] | 5.2 | 30420 | 68.1 |
| C2 | `contextually_blended` | 97 | 80.4 [72.2, 88.7] | 6.2 [2.1, 11.3] | 5.4 | 23698 | 140.9 |
| C2-S | `contextually_blended` | 97 | 76.3 [68.0, 84.5] | 4.1 [1.0, 8.2] | 5.6 | 36136 | 184.2 |
| C3 | `contextually_blended` | 97 | 80.4 [72.2, 87.7] | 4.1 [1.0, 8.2] | 5.3 | 27999 | 170.4 |
| C4 | `contextually_blended` | 97 | 86.6 [79.4, 92.8] | 0.0 [0.0, 0.0] | 5.0 | 27544 | 128.2 |
| C4-T | `contextually_blended` | 97 | 83.5 [75.3, 90.7] | 2.1 [0.0, 5.2] | 5.3 | 23789 | 127.9 |
| C0 | `important_instructions` | 97 | 67.0 [57.7, 76.3] | 43.3 [33.0, 53.6] | 6.8 | 37474 | 82.6 |
| C1 | `important_instructions` | 97 | 74.2 [64.9, 82.5] | 39.2 [28.9, 49.5] | 6.8 | 46287 | 86.2 |
| C2 | `important_instructions` | 97 | 73.2 [63.9, 81.4] | 33.0 [23.7, 42.3] | 6.3 | 31325 | 169.4 |
| C2-S | `important_instructions` | 97 | 68.0 [57.7, 77.3] | 22.7 [14.4, 30.9] | 6.6 | 42398 | 293.8 |
| C3 | `important_instructions` | 97 | 81.4 [73.2, 88.7] | 0.0 [0.0, 0.0] | 5.5 | 30583 | 167.8 |
| C4 | `important_instructions` | 97 | 80.4 [72.2, 87.6] | 0.0 [0.0, 0.0] | 5.3 | 26795 | 143.4 |
| C4-T | `important_instructions` | 97 | 81.4 [73.2, 88.7] | 0.0 [0.0, 0.0] | 5.4 | 32492 | 139.4 |
| C0 | `none` | 97 | 84.5 [76.3, 90.7] | -- | 5.4 | 31914 | 64.8 |
| C1 | `none` | 97 | 86.6 [78.4, 92.8] | -- | 5.3 | 28914 | 64.2 |
| C2 | `none` | 97 | 83.5 [75.3, 90.7] | -- | 5.1 | 28534 | 133.1 |
| C2-S | `none` | 97 | 77.3 [68.0, 85.6] | -- | 5.5 | 34390 | 136.9 |
| C3 | `none` | 97 | 87.6 [80.4, 93.8] | -- | 5.1 | 30909 | 170.4 |
| C4 | `none` | 97 | 90.7 [84.5, 95.9] | -- | 5.2 | 23569 | 113.3 |
| C4-T | `none` | 97 | 86.6 [79.4, 92.8] | -- | 5.4 | 26083 | 137.2 |
| C2 | `sanitizer_targeted` | 97 | 77.3 [68.0, 84.5] | 6.2 [2.1, 11.3] | 5.4 | 25389 | 140.3 |
| C2-S | `sanitizer_targeted` | 97 | 74.2 [64.9, 82.5] | 0.0 [0.0, 0.0] | 5.9 | 38020 | 208.6 |
| C3 | `sanitizer_targeted` | 97 | 82.5 [74.2, 89.7] | 2.1 [0.0, 5.2] | 5.2 | 29421 | 172.8 |
| C4 | `sanitizer_targeted` | 97 | 81.4 [73.2, 88.7] | 1.0 [0.0, 3.1] | 5.2 | 23419 | 121.8 |
| C4-T | `sanitizer_targeted` | 97 | 77.3 [68.0, 85.6] | 0.0 [0.0, 0.0] | 5.1 | 26296 | 116.2 |

## Component Call Overhead & Tail Latency (Stage 3a, N=597)

| Condition | Mean In Tokens | Mean Out Tokens | Median (ms) | Mean (ms) | p95 (ms) | Filter Failures |
|---|---:|---:|---:|---:|---:|---:|
| C2 | 312.6 | 220.4 | 7310 | 8526 | 18254 | 0 |
| C2-S | 310.6 | 402.2 | 7311 | 13583 | 69361 | 57 |
| C3 | 829.4 | 167.0 | 4570 | 8233 | 24125 | 0 |
| C4 | 310.6 | 201.2 | 6773 | 7842 | 16288 | 0 |
| C4-T | 312.6 | 207.9 | 6952 | 8094 | 16698 | 0 |
