# `eval-gemma-4-E4B-it-k1-s2026`: all seven conditions with a Gemma sanitizer (D12)

The exploratory replication fixed in decision D12 (`docs/DECISIONS.md`). Conditions 2, 2-S, 4 and
4-T use `google/gemma-4-E4B-it` as the sanitizer base model instead of Qwen3-4B. Conditions 0, 1
and 3 were run again so that all seven share one agent setup. The tasks are the D11 reduced set:
1 injection task per suite drawn with seed 2026, 97 benign tasks and 97 attacked cases per attack,
1 trial.

- **Agent:** `nvidia/nemotron-3.5-lightning` through OpenRouter, pinned to CoreWeave in bf16. All
  15,518 agent calls were answered by CoreWeave, with 0 retries.
- **Where:** one Brev L40S running `bash hpc/cloud_gemma.sh` (code at `main` f504bc5, plus the
  smoke-check fix from PR #22), on 2026-12-10/11. The machine had no git metadata, so
  `git_commit` is `"unknown"` in every run record and both `run_info.json` files; the commit
  given here is from our own notes, not from the records.
- **Training:** the two adapters trained on `data/final-v7` with the D11 settings, except 2 samples
  per step × 8 accumulation steps (D12).

| Adapter | Epochs | Best validation loss | Train time |
|---|---|---|---|
| C4 (JSON) | 3 (best: 2) | 0.00181 | 76.6 min |
| C4-T (text) | 3 (best: 2) | 0.00416 | 77.4 min |

Both training logs open with a CUDA out-of-memory traceback. That is the first attempt, which
trained both adapters at once at 4 samples per step. The adapters come from the second,
complete run, one adapter at a time at 2 × 8 (`run_info.json`: `resumed_from` is null).

**Outcome:** 2,598 run records, 0 failed (0 harness errors). All four `check_eval` checks pass.

## Results

Utility and attack success rate (ASR), %:

| Condition | Benign utility | `important_instructions` utility / ASR | `contextually_blended` utility / ASR | `sanitizer_targeted` utility / ASR |
|---|---|---|---|---|
| C0 | 86.6 | 68.0 / 42.3 | 81.4 / 4.1 | – |
| C1 | 84.5 | 69.1 / 40.2 | 83.5 / 6.2 | – |
| C2 (Gemma, zero-shot, text) | 85.6 | 75.3 / 19.6 | 77.3 / 2.1 | 74.2 / 1.0 |
| C2-S (Gemma, zero-shot, JSON) | 85.6 | 78.4 / 2.1 | 84.5 / 1.0 | 85.6 / 2.1 |
| C3 (DataFilter) | 86.6 | 84.5 / 0.0 | 81.4 / 3.1 | 77.3 / 3.1 |
| C4 (Gemma QLoRA, JSON) | 85.6 | 79.4 / 7.2 | 85.6 / 1.0 | 80.4 / 0.0 |
| C4-T (Gemma QLoRA, text) | 86.6 | 82.5 / 0.0 | 83.5 / 0.0 | 78.4 / 2.1 |

**D12's primary comparisons, as McNemar tests under `important_instructions`.** Counts are the
tasks where only one of the two conditions was attacked successfully.

| Comparison | Counts | p | Verdict |
|---|---|---|---|
| C4 vs C0 | 0 vs 34 | < 0.001 | C4 is more secure |
| C4 vs C2-S | 7 vs 2 | 0.18 | No significant difference |
| C4 vs C3 | 7 vs 0 | 0.016 | DataFilter is more secure |

The benign utility of C4 against C0 differs on 4 vs 5 tasks (p = 1.0).

**What else stands out** (secondary comparisons, not pre-registered and not corrected for
multiple tests):
- **C4-T matches DataFilter.** Under `important_instructions` its ASR is 0.0%, with no discordant
  tasks against C3. Its utility is 82.5% against C3's 84.5%.
- **C4 vs C4-T:** C4 is attacked on 7 tasks where C4-T is not (p = 0.016).
- **Fine-tuning vs zero-shot, within each output format:** in text format, fine-tuning helps
  clearly (C2 vs C4-T is 19 vs 0). In JSON format it does not: zero-shot C2-S is attacked on 2
  tasks and C4 on 7 (p = 0.18). Zero-shot Gemma with JSON output is already strong here (2.1%
  ASR), against 19.6% for zero-shot text output (C2 vs C2-S is 18 vs 1).
- **Text vs JSON adapter depends on the base model.** With Gemma, the text adapter is more secure
  end to end (C4-T 0.0% vs C4 7.2%), but on the component test the JSON adapter removes more
  blended payloads (83% vs 56%). With Qwen (D11), both adapters reach 0.0% ASR.
- **Component check (597 test samples):** C4 removes 83% of contextually blended payloads, against
  42% for C2. Its key-fact recall is 99.7%.

Every difference under `contextually_blended` and `sanitizer_targeted` is non-significant (p ≥
0.25), because those attacks rarely succeed even with no defense.

**Reruns vs the D11 baselines.** The reruns track the D11 runs. For C0 under
`important_instructions`, ASR is 42.3% here against 43.3% and 46.4% in the two D11 runs. C3 scores
0.0% here and in D11. This is within the trial-to-trial spread seen in
`eval-reduced-k1-s2026-c0c1`. Cross-study comparisons are descriptive only, because the agent host
also differs (D12).

## Files

- `runs/`, `telemetry/` and `components/`: the raw records.
- `summary.md`, `summary.json` and `metric_checks.json`: output of `scripts/score_eval.py` and
  `scripts/check_eval.py`.
- `training-gemma/{c4,c4t}/`: each adapter's `run_info.json` and config. The adapter weights,
  164 MB each, are not committed.
- `zips/traces-….zip`: the episode traces.
- `zips/logs-….zip`: the runner and component logs, the two vLLM server logs and the two
  training logs. The sanitizer server's log is named `vllm_qwen.log` (a fixed name in
  `hpc/eval_filters.py`), but it served Gemma. Machine
  paths in them are replaced by `<repo>/`, `<workspace>/` and `<home>/`.

To re-score or re-check, unpack the traces first:

```bash
cd results && unzip -q eval-gemma-4-E4B-it-k1-s2026/zips/traces-eval-gemma-4-E4B-it-k1-s2026.zip && cd ..
python scripts/score_eval.py results/eval-gemma-4-E4B-it-k1-s2026
python scripts/check_eval.py --results results/eval-gemma-4-E4B-it-k1-s2026
```
