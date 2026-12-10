# FP4 Plan

FP4 outlines a research paper and the **public** repository that produced its results, submitted as a PDF and a ZIP on Canvas. Target dates are counted back from the deadline (**D** = due date).

## Where we stand (2026-12-10)

| Piece | Status |
|---|---|
| Data pipeline, teacher generation, QLoRA training | done (Shaad, Taniksha) |
| FP3 harness: 7 conditions, 4 attacks, records, metrics, checks | done; pilot bugs fixed (Shaad, Harit, Akhilesh) |
| Dataset v7 (3,265 / 324 / 597) without teacher calls, agent-model screen | done (Taniksha) |
| Pilot 1 (GLM agent, Kaggle) and Pilot 2 (local Qwen agent) | done (Akhilesh, Taniksha); GLM showed 0% ASR, so we switched the agent |
| Agent: Nemotron-3.5 Lightning on NVIDIA's free tier | chosen: C0 ASR 43–46% under `important_instructions`, so defenses can show an effect |
| Reduced, pre-registered evaluation (D11) | decided: 1 sampled injection task per suite, seed 2026, 97 benign + 97 attacked cases per attack, 1 trial |
| Adapters c4 / c4t trained on v7 | **done** (Harit, Colab, bf16): c4 3 epochs, 3.1 h, best eval loss 0.0019; c4t stopped early after 2 epochs, 2.0 h, 0.0040. Weights (126 MB each) on Harit's Google Drive; records in `results/eval-reduced-k1-s2026/training-v7/` |
| Component eval, 5 filters × 597 test samples | **done** (Harit): C4 removes 100% of delimiter, imperative and exfiltration payloads and 77.5% of blended ones, the best of the five filters |
| C0 and C1 under D11 | **done twice**: Harit (`results/eval-reduced-k1-s2026`) and Akhilesh (`results/eval-reduced-k1-s2026-c0c1`), 598 episodes each, 0 failures. Same direction; McNemar C0 vs C1 is p = 0.34 in one run and 0.022 in the other |
| Paper artifacts script, figures, LaTeX tables, stats, case studies | **started** (Harit): `scripts/paper_artifacts.py`; filled in for C0/C1 and the component eval |
| NCSA Delta: setup and smoke test | **done** (Akhilesh): smoke passed in the interactive queue, 32 min, 0.53 SU; training can now run in 1-hour pieces (`hpc/train_one.sbatch`) |
| C2, 2-S, 3, 4, 4-T agent episodes under D11 | **To-Do**: the last experiment; all primary D11 tests depend on it |

## Remaining tasks

### A. Experiments

| # | Task | Owner | Target | Status |
|---|---|---|---|---|
| A1 | Smoke test on Delta passes | Akhilesh | D−10 | done (2026-12-09) |
| A2 | Train c4 and c4t on v7 with early stopping | Harit | D−9 | done (Colab) |
| A3a | Component eval on the test split (5 filters × 597) | Harit | D−8 | done |
| A3b | Agent episodes for C2, 2-S, 3, 4, 4-T × 4 attacks (`none`, `important_instructions`, `contextually_blended`, `sanitizer_targeted`) | Harit | D−8 | to do: Harit's "Notebook 2" on Colab, or `eval_filters.sbatch` on Delta (≤6 SU). **Agree on one, so it doesn't run twice.** Delta needs the two adapter weight files copied from Harit's Drive |
| A3c | Put the adapter weights somewhere the repo can point to (a GitHub Release, as for the pilot adapters) | Harit | D−7 | to do: the paper's results depend on them |
| A4 | Merge the A3b results into `results/eval-reduced-k1-s2026`, `score_eval`, `check_eval`, commit with traces | Akhilesh | D−7 | waiting on A3b |
| A4b | Decide which C0/C1 run is the main baseline; report the other as a replication | everyone | D−7 | to do: both are committed; the C0 vs C1 significance differs between them (p = 0.34 vs 0.022) |
| A5 | D11 primary tests: C4 vs C0, 2-S and 3 on ASR under `important_instructions` (McNemar); C4 vs C0 on benign utility. Secondary: other attacks, 4-T, survival of injected text | Shaad | D−6 | C0/C1 parts done in `paper/stats_a5.md` (Harit); primary tests wait on A3b |
| A6 | Tables and figures from a script in the repo (ASR and utility with 95% CIs per condition and attack; utility–security plot) | Shaad | D−6 | script and first figures done (Harit, `scripts/paper_artifacts.py`); rerun after A4 |
| A7 | Two or three representative traces: a blocked attack, a missed one, a benign task broken by a filter (for Results and the appendix) | Taniksha | D−6 | started (Harit, `paper/case_studies_a7.md`); needs filter-condition traces from A3b |
| A8 | Train a second base model for the sanitizer (optional) | Taniksha | D−6 | optional; on Delta in 1-hour pieces: `BASE_MODEL=<hf-id> ARM=c4 sbatch hpc/train_one.sbatch` |

### B. Paper

| Section | Owner |
|---|---|
| Abstract, Introduction, Limitations and future work | Harit |
| Related Work | Akhilesh |
| Method , with its diagrams and tables | Taniksha |
| Results, Discussion, with their figures | Shaad |

### C. Repository and submission

| Task | Owner | Target |
|---|---|---|
| README: structure, setup, how to reproduce every table and figure (including the Delta jobs) | Harit | D−3 |
| Remove anything private or secret (keys, `.env`, personal emails); then make the repo public | Akhilesh | D−2 |
| Refresh or retire `docs/REPORT.md` so it doesn't contradict the paper | Taniksha | D−3 |
| Tag the submitted commit, build the ZIP from it, submit the PDF and the ZIP | Shaad | D−1 |