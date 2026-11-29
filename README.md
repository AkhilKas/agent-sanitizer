# Group 4 — Prompt-Free Structural Sanitization Model in an AI Agent Context

[![CI Pipeline](https://github.com/org/group4-agent-sanitizer/actions/workflows/ci.yml/badge.svg)](https://github.com/org/group4-agent-sanitizer/actions)

Research codebase and evaluation harness for **Group 4 (Training and Benchmarking a Sanitization Model in an AI Agent Context)**. This repository implements our prompt-free 4B QLoRA-tuned structural sanitizer (`Qwen/Qwen3-4B-Instruct-2507`), deterministic typed-field verbatim validator, disjoint synthetic data pipeline, and seven-condition `AgentDojo` (`v1.2.2` / `agentdojo==0.1.35`) benchmark harness.

- **How to run every script, end to end:** [USEME.md](USEME.md)
- **FP3 harness (W10b layout) and sample records:** [FP3/](FP3/). It is the only copy of
  the harness, and it imports the schemas, validator and sanitizer prompt from this package.
- **Early FP3 report draft, written before the pilots (the report itself is submitted as a PDF):** [docs/FP3_report.md](docs/FP3_report.md)
- **Design decisions made after FP2 (model choice, per-record sanitizing, schemas, harness):** [docs/DECISIONS.md](docs/DECISIONS.md)

---

## Repository Structure

```text
group4-agent-sanitizer/
├── .github/
│   └── workflows/
│       └── ci.yml                       # GitHub Actions CI: Ruff lint/format + Pytest unit/integration matrix
├── FP3/                             # FP3 harness: app/ (defended agent), evals/ -- see FP3/README.md
├── configs/
│   ├── dataset.json                     # Recipe for the final dataset (scripts/build_dataset.py)
│   └── experiment.yaml                  # Frozen experiment parameters, model IDs, and attack families
├── scripts/
│   ├── format_datasets.py               # public datasets -> standard JSONL (+ quarantine)
│   ├── generate_samples.py              # teacher data via Claude Code / Codex
│   ├── build_dataset.py                 # combine all sources into data/final/{train,val,test}
│   └── finetune_qlora.py                # QLoRA training for Conditions 4 and 4-T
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
│       └── training/
│           ├── __init__.py
│           └── qlora_config.py          # QLoRA SFT hyperparameters and the sanitizer prompt (shared with FP3)
├── tests/
│   ├── unit/
│   │   ├── test_schemas_and_validator.py
│   │   ├── test_data_pipeline.py
│   │   └── test_dataset_builder.py
│   └── integration/
│       └── test_pipeline_hygiene.py     # Holdout contamination guard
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
pip install -e ".[dev]"
cp .env.example .env
```

To install full `AgentDojo` (`0.1.35`) and QLoRA training dependencies on a GPU node:

```bash
pip install -e ".[dev,agentdojo,train]"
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

The harness lives in [FP3/](FP3/) and runs from that folder:

```bash
cd FP3
pip install -r requirements.txt                                  # installs this package too (-e ..)
python run_eval.py --condition all --attack none --offline       # AgentDojo + all 7 conditions, no network
python check_eval.py                                             # FP3 evaluation checks
python run_eval.py --condition all --attack none --pilot         # FP3 pilot (needs the agent API key and filter servers)
```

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
