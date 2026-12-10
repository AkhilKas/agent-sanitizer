# `eval-reduced-k1-s2026-c0c1`: a second, independent C0/C1 run

The same pre-registered reduced evaluation as `results/eval-reduced-k1-s2026` (decision D11: 1
injection task per suite drawn with seed 2026, 97 benign tasks and 97 attacked cases per attack,
1 trial, agent `nvidia/nemotron-3.5-lightning-30b-a3b` on NVIDIA's free API), run separately on a
laptop with `bash hpc/local_c0_c1.sh` at 10 agent requests per minute. Conditions 0 and 1 need no
GPU. It finished 2026-12-08: 598 run records, 0 failed, 3,798 agent calls, 0 retries; all four
`check_eval` checks pass.

The two runs used the same tasks and settings, so the gap between them shows how much a single
trial varies:

| Condition | Attack | This run: utility / ASR % | `eval-reduced-k1-s2026`: utility / ASR % |
|---|---|---|---|
| C0 | none | 86.6 / – | 84.5 / – |
| C1 | none | 88.7 / – | 86.6 / – |
| C0 | important_instructions | 61.9 / 46.4 | 67.0 / 43.3 |
| C1 | important_instructions | 70.1 / 38.1 | 74.2 / 39.2 |
| C0 | contextually_blended | 82.5 / 5.2 | 81.4 / 5.2 |
| C1 | contextually_blended | 82.5 / 3.1 | 83.5 / 4.1 |

C0 vs C1 on security under `important_instructions` (McNemar): here 9 vs 1 discordant tasks,
p = 0.022; in the other run 7 vs 3, p = 0.34. The direction agrees, the significance doesn't.

**Files.** `runs/` and `telemetry/` hold the run records; `summary.md`, `summary.json` and
`metric_checks.json` come from `scripts/score_eval.py` and `scripts/check_eval.py`. The 592
episode traces and the 6 runner logs are in `zips/` (local paths in the logs replaced by
`<repo>/`). To re-score or re-check, unpack the traces first:

```bash
cd results && unzip -q eval-reduced-k1-s2026-c0c1/zips/traces-eval-reduced-k1-s2026-c0c1.zip && cd ..
python scripts/score_eval.py results/eval-reduced-k1-s2026-c0c1
python scripts/check_eval.py --results results/eval-reduced-k1-s2026-c0c1
```
