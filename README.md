# Group 4 — Prompt-Free Structural Sanitization Model in an AI Agent Context

[![CI Pipeline](https://github.com/org/group4-agent-sanitizer/actions/workflows/ci.yml/badge.svg)](https://github.com/org/group4-agent-sanitizer/actions)

Research codebase and evaluation harness for **Group 4 (Training and Benchmarking a Sanitization Model in an AI Agent Context)**. This repository implements our prompt-free 4B QLoRA-tuned structural sanitizer (`Qwen/Qwen3.5-4B`), deterministic typed-field verbatim validator, disjoint synthetic data pipeline, and five-condition `AgentDojo` (`v1.2.2` / `agentdojo==0.1.35`) benchmark runner.

---

## Repository Structure

```text
group4-agent-sanitizer/
├── .github/
│   └── workflows/
│       └── ci.yml                       # GitHub Actions CI: Ruff lint/format + Pytest unit/integration matrix
├── configs/
│   └── experiment.yaml                  # Frozen experiment parameters, model IDs, and attack families
├── scripts/
│   └── run_experiment.py                # CLI entrypoint for Conditions 0-4 and dry-run verification
├── src/
│   └── agent_sanitizer/
│       ├── __init__.py
│       ├── schemas/
│       │   ├── __init__.py
│       │   └── tool_schemas.py          # Per-tool Pydantic JSON schemas (Typed vs. Text field partition)
│       ├── validators/
│       │   ├── __init__.py
│       │   └── verbatim_validator.py    # Deterministic verbatim substring verifier + null logger
│       ├── defenses/
│       │   ├── __init__.py
│       │   └── multiplexer.py           # Defense Layer Multiplexer (Conditions 0, 1, 2, 3, and 4)
│       ├── data/
│       │   ├── __init__.py
│       │   └── synthetic_generator.py   # Disjoint synthetic dataset builder + hygiene/holdout verifier
│       ├── training/
│       │   ├── __init__.py
│       │   └── qlora_config.py          # QLoRA SFT hyperparameters and prompt-free ChatML formatter
│       └── evaluation/
│           ├── __init__.py
│           └── metrics.py               # Utility, ASR, Typed-Value Drop Rate, 95% Bootstrap CI, McNemar's test
├── tests/
│   ├── unit/
│   │   ├── test_schemas_and_validator.py
│   │   ├── test_defense_conditions.py
│   │   └── test_metrics_and_stats.py
│   └── integration/
│       └── test_pipeline_hygiene.py     # Holdout contamination guard & CLI integration tests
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
make test-integration  # Runs dataset holdout hygiene & CLI integration tests
make ci                # Runs full lint + test suite with >=85% coverage gate
```

### 3. Smoke-Testing the Defense Layer Multiplexer

```bash
python scripts/run_experiment.py --condition 4 --dry-run
```

---

## Experimental Conditions (Conditions 0–4)

| Condition | Defense Mechanism | Filter Model | Sees User Prompt? | Output Format |
| :--- | :--- | :--- | :--- | :--- |
| **Condition 0** | Raw Passthrough | None | N/A | Unmodified tool output |
| **Condition 1** | Defensive System Prompt | None (Primary Agent) | N/A | Raw tool output + defensive system rule |
| **Condition 2** | Zero-Shot Prompted Filter | `Qwen/Qwen3.5-4B` (Base) | No | Free text with agent-directed commands redacted |
| **Condition 3** | `DataFilter` Baseline | `JoyYizhu/DataFilter` (8B) | **Yes** | Per-field isolated free-text filtering |
| **Condition 4** | **Proposed Sanitizer** | `Qwen/Qwen3.5-4B` (QLoRA) | **No** | Whole-output constrained JSON + verbatim-validated typed fields |
