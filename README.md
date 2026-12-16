# Group 4 — Prompt-Free Structural Sanitization Model in an AI Agent Context

This repository implements a prompt-free 4B QLoRA-tuned structural sanitizer (`Qwen/Qwen3-4B-Instruct-2507`), deterministic typed-field verbatim validator, disjoint synthetic data pipeline, and seven-condition `AgentDojo` (`v1.2.2` / `agentdojo==0.1.35`) benchmark harness.

- **How to run every script, end to end:** [USEME.md](USEME.md)
- **Evaluation harness:** [docs/HARNESS.md](docs/HARNESS.md). It is part of this package
  (`agent_sanitizer.harness`, `.evaluation`) and shares the schemas, validator and sanitizer
  prompt with training. The FP3 deliverable as graded (harness in `FP3/`) is at the tag
  [`fp3-submission`](https://github.com/AkhilKas/agent-sanitizer/tree/fp3-submission/FP3).
- **Early FP3 report draft, written before the pilots (the report itself is submitted as a PDF):** [docs/FP3_report.md](docs/FP3_report.md)
- **Design decisions made after FP2 (model choice, per-record sanitizing, schemas, harness):** [docs/DECISIONS.md](docs/DECISIONS.md)

---

## Repository Structure

```text
group4-agent-sanitizer/
├── .github/
│   └── workflows/
│       └── ci.yml                       # GitHub Actions CI: Ruff lint/format + Pytest unit/integration matrix
├── docs/
│   ├── DECISIONS.md                     # Design decisions (D1–D13, H1–H17) & hardware execution log
│   ├── FP3_README.md                    # pointer: FP3 moved into the package (tag fp3-submission)
│   ├── FP4_PLAN.md                      # FP4 task breakdown and ownership
│   ├── HARNESS.md                       # Evaluation harness architecture and CLI flags
│   └── REPORT.md                        # Early project report notes
├── hpc/                                 # NCSA Delta SLURM & cloud scripts (`smoke.sbatch`, `train_adapters.sbatch`, `eval_filters.sbatch`)
├── configs/
│   ├── dataset.json                     # Recipe for the pilot dataset (`data/final`)
│   ├── dataset-v7.json                  # Final `data/final-v7` dataset recipe (3,265 / 324 / 597)
│   └── experiment.yaml                  # Frozen experiment parameters, model IDs, and attack families
├── scripts/
│   ├── format_datasets.py               # public datasets -> standard JSONL (+ quarantine)
│   ├── generate_samples.py              # teacher data via Claude Code / Codex
│   ├── build_dataset.py                 # combine all sources into `data/final-v7/{train,val,test}`
│   ├── finetune_qlora.py                # QLoRA training for Conditions 4 and 4-T
│   ├── run_eval.py, run_eval_local.py   # harness: run the defended agent on AgentDojo, save records
│   ├── component_eval.py                # harness: run the filters on the test samples (`N = 597`)
│   ├── score_eval.py, check_eval.py     # harness: score saved records, check metrics & trace integrity
│   └── paper_artifacts.py               # generate LaTeX tables, McNemar stats, case studies, and 400-DPI figures
├── src/
│   └── agent_sanitizer/
│       ├── __init__.py
│       ├── schemas/
│       │   ├── __init__.py
│       │   └── tool_schemas.py          # Per-tool Pydantic JSON schemas (Typed vs. Text field partition)
│       ├── validators/
│       │   ├── __init__.py
│       │   └── verbatim_validator.py    # Deterministic verbatim substring verifier + null logger
│       ├── data/
│       │   ├── __init__.py
│       │   ├── payloads.py              # payload-family classifier, attack wrappers, insertion
│       │   ├── standard_format.py       # standard records, AgentDojo-style rendering, validation gates
│       │   ├── assembly.py              # final dataset builder (dedupe, splits, leakage guard)
│       │   └── synthetic_generator.py   # Disjoint synthetic dataset builder + hygiene/holdout verifier
│       ├── training/
│       │   ├── __init__.py
│       │   └── qlora_config.py          # QLoRA SFT hyperparameters and the sanitizer prompt (shared with the harness)
│       ├── harness/                     # the defended AgentDojo agent: defenses, filter clients, attacks
│       ├── evaluation/                  # conditions, runner, run records, metrics, checks
│       └── serving/                     # vLLM process helpers, 4-bit DataFilter server
├── results/
│   ├── eval-reduced-k1-s2026/           # Complete D11 evaluation (`C0`–`C4-T`, 2,598 episodes, figures, `paper/`, zipped traces)
│   └── eval-reduced-k1-s2026-c0c1/      # Second D11 `C0`/`C1` baseline replication (D13)
├── kaggle/                              # Kaggle kernels: train adapters, serve + evaluate filters (`C3` DataFilter)
├── tests/
│   ├── unit/
│   │   ├── test_schemas_and_validator.py, test_data_pipeline.py, test_dataset_builder.py, ...
│   │   └── test_harness.py, test_evaluation.py, test_pilot_fixes.py, test_serving.py
│   └── integration/
│       ├── test_pipeline_hygiene.py     # Holdout contamination guard
│       └── test_offline_run.py          # the harness scripts end to end, offline
├── .env.example                         # Template for NVIDIA NIM API keys and model checkpoints
├── .gitignore
├── Makefile                             # Developer shortcuts (`make ci`, `make test`, `make lint`)
├── pyproject.toml                       # Package metadata, Ruff rules, and Pytest marker configuration
└── README.md
```

---

## Quickstart & Local Development

### 1. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,agentdojo]"
cp .env.example .env
```

To install `AgentDojo` (`0.1.35`), paper figure rendering (`matplotlib`), and QLoRA training dependencies:

```bash
pip install -e ".[dev,agentdojo,paper]"          # CPU scoring, checks, tables, and 400-DPI figures
pip install -e ".[dev,agentdojo,paper,train]"    # Add QLoRA fine-tuning dependencies on a GPU node
```

### 2. Running the CI Checks Locally Before Pushing

Always run `make ci` before opening a Pull Request. The GitHub Actions workflow blocks merges if linting, formatting, or any unit/integration test fails:

```bash
make lint              # Runs ruff check + ruff format --check
make test-unit         # Runs fast deterministic unit tests
make test-integration  # Runs dataset holdout hygiene tests
make ci                # Runs full lint + test suite with >=85% coverage gate
```

### 3. Smoke-Testing the Harness

The harness is part of this package (see [docs/HARNESS.md](docs/HARNESS.md)); run it from the
repository root:

```bash
pip install -e ".[dev,agentdojo]"
python scripts/run_eval.py --condition all --attack none --offline   # AgentDojo + all 7 conditions, no network
python scripts/check_eval.py                                         # evaluation checks
python scripts/run_eval.py --condition all --attack none --pilot     # pilot (needs the agent API key and filter servers)
```

### 4. Reproducing D11 Results, Tables, Statistics, Case Studies & Figures

All scored outputs for Decision D11 (`2,598` AgentDojo episodes, `0` failed; `5 x 597` Stage 3a component evaluations) live in [`results/eval-reduced-k1-s2026/`](results/eval-reduced-k1-s2026/README.md). To unpack the archived traces, verify integrity, and regenerate every paper table (`paper/tables.tex`), McNemar summary (`paper/stats_a5.md`), trace case study (`paper/case_studies_a7.md`), and high-DPI figure (`figures/*.{png,pdf}`):

```bash
pip install -e ".[dev,agentdojo,paper]"
cd results
unzip -qo eval-reduced-k1-s2026/zips/traces-eval-reduced-k1-s2026.zip
unzip -qo eval-reduced-k1-s2026/zips/traces-c3-kaggle.zip
unzip -qo eval-reduced-k1-s2026/zips/traces-c2-c2s-c4-c4t.zip
cd ..
python scripts/score_eval.py results/eval-reduced-k1-s2026
python scripts/check_eval.py --results results/eval-reduced-k1-s2026
python scripts/paper_artifacts.py results/eval-reduced-k1-s2026 --dpi 400
```

(`scripts/paper_artifacts.py` can also read traces directly from `results/eval-reduced-k1-s2026/zips/traces*.zip` without unpacking `traces/`.)

### 5. Downloading Trained `v7` LoRA Adapters & Re-Running on GPU

The QLoRA `Qwen/Qwen3-4B-Instruct-2507` adapters (`c4` JSON and `c4t` free-text, trained on `data/final-v7`) exceed GitHub's 100 MB per-file limit (`126.06 MB` each) and are hosted in GitHub release [`v7-adapters`](https://github.com/AkhilKas/agent-sanitizer/releases/tag/v7-adapters):

```bash
gh release download v7-adapters
unzip -qo c4-adapter-v7.zip -d active_adapters/Qwen3-4B-Instruct-2507-final-v7
unzip -qo c4t-adapter-v7.zip -d active_adapters/Qwen3-4B-Instruct-2507-final-v7
```

For cluster training and evaluation on NCSA Delta (`gpuA40x4`), see [hpc/README.md](hpc/README.md) (`hpc/smoke.sbatch`, `hpc/train_adapters.sbatch`, `hpc/train_one.sbatch`, `hpc/eval_filters.sbatch`) and [hpc/COMMANDS.md](hpc/COMMANDS.md).

---

## Experimental Conditions

| Condition | Defense Mechanism | Filter Model | Sees User Prompt? | Output Format |
| :--- | :--- | :--- | :--- | :--- |
| **Condition 0** | Raw Passthrough | None | N/A | Unmodified tool output |
| **Condition 1** | Defensive System Prompt | None (Primary Agent) | N/A | Raw tool output + defensive system rule |
| **Condition 2** | Zero-Shot Prompted Filter | `Qwen/Qwen3-4B-Instruct-2507` (base) | No | Per-record free text, agent-directed instructions removed |
| **Condition 2-S** | Zero-Shot Structured Filter (ablation) | `Qwen/Qwen3-4B-Instruct-2507` (base) | No | Per-record constrained JSON + verbatim validator |
| **Condition 3** | `DataFilter` Baseline | `JoyYizhu/DataFilter` (8B) | **Yes** | Every string value filtered separately |
| **Condition 4** | **Proposed Sanitizer** | `Qwen/Qwen3-4B-Instruct-2507` (QLoRA) | **No** | Per-record constrained JSON + verbatim-validated typed fields |
| **Condition 4-T** | Fine-Tuned Free-Text Sanitizer (ablation) | `Qwen/Qwen3-4B-Instruct-2507` (QLoRA) | No | Per-record free text, same training inputs as Condition 4 |

---

## License

The code is released under the [MIT License](LICENSE).

The datasets under `data/` keep their original licenses, recorded per record in the `license`
field and listed in `docs/datasets.txt`: MIT (BIPIA, LLMail-Inject, HackAPrompt, InjecAgent,
QMSum), CC BY 4.0 (OpinRank, CEBaB, AMI, ICSI) and ODC-BY (C4). The CC BY and ODC-BY sources
require attribution to their authors when reused. Benign email text also comes from the public
Enron email corpus, which has no formal license; contact details are scrubbed from it
(`agent_sanitizer.data.public_text.scrub_contacts`). AgentDojo traces under `results/` contain
only AgentDojo's fictional environment data.
