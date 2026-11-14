# Group 4 — Prompt-Free Structural Sanitization Model in an AI Agent Context

[![CI Pipeline](https://github.com/org/group4-agent-sanitizer/actions/workflows/ci.yml/badge.svg)](https://github.com/org/group4-agent-sanitizer/actions)

Research codebase and evaluation harness for **Group 4 (Training and Benchmarking a Sanitization Model in an AI Agent Context)**. This repository implements our prompt-free 4B QLoRA-tuned structural sanitizer (`Qwen/Qwen3-4B-Instruct-2507`), deterministic typed-field verbatim validator, disjoint synthetic data pipeline, and seven-condition `AgentDojo` (`v1.2.2` / `agentdojo==0.1.35`) benchmark harness.

- **How to run every script, end to end:** [USEME.md](USEME.md)
- **FP3 harness (self-contained, W10b layout), report and sample records:** [FP3/](FP3/)
- **Design decisions made after FP2 (model choice, per-record sanitizing, schemas, harness):** [docs/DECISIONS.md](docs/DECISIONS.md)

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
│   ├── format_datasets.py               # (b) public datasets -> standard JSONL (+ quarantine)
│   ├── generate_samples.py              # (a) teacher data via Claude Code / Codex + SFT assembly
│   ├── finetune_qlora.py                # (c) QLoRA training for Conditions 4 and 4-T
│   ├── run_harness.py                   # FP3 harness: AgentDojo x 7 conditions x attacks x trials
│   ├── analyze_results.py               # FP2 metrics from run records: utility / ASR / CIs / McNemar / cost
│   ├── check_metrics.py                 # FP3 evaluation checks (ground truth, 77 multi-tool tasks, scorers, records)
│   ├── eval_components.py               # FP2 stage 3: filters on the synthetic test split
│   └── run_experiment.py                # one-condition dry-run smoke check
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

### 3. Smoke-Testing the Defense Layer and the Harness

```bash
python scripts/run_experiment.py --condition 4 --dry-run   # one condition, one email, no models
python scripts/run_harness.py --offline-smoke               # AgentDojo + all 7 conditions, no network
python scripts/check_metrics.py                             # FP3 evaluation checks
python scripts/run_harness.py --pilot --attack none         # FP3 pilot (needs the agent API key and filter servers)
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
