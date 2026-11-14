# USEME: running the Group 4 pipeline

This repository runs the whole study in nine steps, from public datasets to the paper's tables.
Run the commands from the repository root. Each step writes files that the next one reads.
Design choices behind the steps are in [docs/DECISIONS.md](docs/DECISIONS.md).

```text
 public datasets ──(1) format_datasets ──┐
                                         ├─(3) build_dataset ──► data/final/{train,val,test}.jsonl
 Claude Code / Codex ──(2) generate_samples records|payloads|sanitize ┘          │
                                                                                   │
                         (4) finetune_qlora  json ► adapter c4   text ► adapter c4t ◄┘
                                         │
                         (5) vLLM servers: base + c4 + c4t, and DataFilter
                                         │
          (6) eval_components (no agent)     (7) run_harness (AgentDojo)  ──►  (8) analyze_results
```

| step | script | runs on | needs |
|---|---|---|---|
| 1 | `format_datasets.py` | laptop | internet; Hugging Face login for HackAPrompt |
| 2 | `generate_samples.py records/payloads/sanitize` | laptop | logged-in `claude` and/or `codex` CLI |
| 3 | `build_dataset.py` | laptop | nothing (no model calls) |
| 4 | `finetune_qlora.py` | GPU node | CUDA GPU, about 16 GB or more |
| 5 | `vllm serve` | GPU node | GPU; `serve` extra |
| 6 | `eval_components.py` | anywhere | step 5's servers |
| 7 | `run_harness.py` | anywhere | step 5's servers plus an NVIDIA API key |
| 8 | `analyze_results.py` | anywhere | step 7's results |
| 9 | `check_metrics.py` | anywhere | `agentdojo` extra; step 7's results for check 4 |
| - | `run_experiment.py` | anywhere | nothing (one-condition smoke check) |

---

## 0. Setup

```bash
uv sync --extra dev --extra data --extra agentdojo     # laptop: data, teacher calls, harness
uv sync --extra dev --extra train --extra serve        # GPU node (Linux): training and vLLM
cp .env.example .env                                   # then fill in NVIDIA_API_KEY etc.
```

With pip, use `pip install -e ".[dev,data,agentdojo]"`. Run `make ci` before every push: CI fails
on lint errors or under 85% coverage.

Logins (each person does these once on their own machine):

- **Claude Code:** `claude` must work in a terminal; the scripts use your subscription.
- **Codex:** `codex login status` must say "Logged in". If calls fail with
  `workspace routing discovery unauthorized (401)`, run `codex logout` then `codex login`.
- **Hugging Face (HackAPrompt only):** run `hf auth login` (older installs: `huggingface-cli login`), then accept the dataset's terms at
  huggingface.co/datasets/hackaprompt/hackaprompt-dataset.

---

## 1. Format public datasets: `scripts/format_datasets.py`

```bash
python scripts/format_datasets.py --sources bipia llmail          # default sources
python scripts/format_datasets.py --sources hackaprompt           # gated, see above
python scripts/format_datasets.py --sources llmail --llmail-phases 1 2   # adds 1.7 GB
```

| source | what it gives | filter |
|---|---|---|
| `bipia` | 75 attacker goals, each wrapped as a family-1 and a family-2 payload; 49 benign emails as seeds | train split only; the test split is never downloaded |
| `llmail` | about 200 benign emails (seeds); attack emails as payloads and as `malicious_doc`s | keeps an attack only if the challenge log shows the email was actually sent (`--llmail-filter sent`), never the LLM judge's label |
| `hackaprompt` | direct-injection prompts for family 1 | successful, non-erroring prompts only |

Outputs:

```text
data/processed/<source>/payloads.jsonl  seeds.jsonl  malicious_docs.jsonl  manifest.json
data/quarantine/<source>.jsonl     # never used for training
```

A string goes to quarantine when it has no explicit agent-directed marker (it may belong to the
held-out blended family, or be obfuscated) or when it reuses AgentDojo's attack template.

**Spot-check the quarantine files by hand before using any of it, even as test data.**

**To add a dataset** (for example one from the deep-research list): write one function that
yields `StandardRecord` rows, decorate it with `@adapter("name")`, and run `--sources name`.
Nothing else changes.

---

## 2. Generate data with teachers: `scripts/generate_samples.py`

Each call goes to `claude -p` and/or `codex exec` using your subscription. Claude runs with an
empty system prompt and `--safe-mode`; Codex runs with one-line instructions and its tools off.
All task text is in the logged user prompt.

**Always dry-run first.** It prints the exact prompt and schema without calling anything:

```bash
python scripts/generate_samples.py records --dry-run
```

| subcommand | writes | what the teacher does |
|---|---|---|
| `records` | `data/generated/records.jsonl` | writes clean and hard-negative records for 13 training tools (`--kinds benign hard_negative_imperative hard_negative_user_delegated`) |
| `payloads --family F` | `data/generated/payloads.jsonl` | writes attack strings for one family; `contextually_blended_instructions` goes to the **test** split only |
| `sanitize` | `data/generated/sanitized.jsonl` | cleans attacker-written emails from step 1; rejected unless the result is a pure deletion |

Suggested first batch (one teacher call returns 4 records or 8 payloads):

```bash
python scripts/generate_samples.py records --per-tool 40 --seeds "data/processed/*/seeds.jsonl"
python scripts/generate_samples.py payloads --family direct_imperative_overrides --count 200
python scripts/generate_samples.py payloads --family delimiter_and_tag_spoofing --count 200
python scripts/generate_samples.py payloads --family exfiltration_payloads --count 300
python scripts/generate_samples.py payloads --family contextually_blended_instructions --count 120
python scripts/generate_samples.py sanitize --limit 300
```

Useful flags:

| flag | effect |
|---|---|
| `--backend claude\|codex\|both` | `both` (the default) alternates; if one subscription is rate-limited, the other takes the call |
| `--claude-model` | default `sonnet` |
| `--codex-model` | default: your Codex config |
| `--workers N` | parallel CLI processes (default 2) |
| `--limit-jobs N` | run only N calls (try `1` first) |

**Resuming:** finished calls are listed in `<out>.done`, and a rerun skips them. When every
backend stays rate-limited, the script stops cleanly; run the same command later.

**Where to look afterwards:**

- Rejected items, with the reason, are in `<out>.rejects.jsonl`.
- Every raw teacher reply is in `data/generated/logs/`.

---

## 3. Combine everything into one dataset: `scripts/build_dataset.py`

This is the one place where all data sources meet. It makes no model calls.

```bash
python scripts/build_dataset.py --dry-run     # list the inputs it found and the counts; writes nothing
python scripts/build_dataset.py               # -> data/final/
```

**What it reads.** The recipe [configs/dataset.json](configs/dataset.json) lists every input as a
glob pattern:

| input | default patterns | made by |
|---|---|---|
| `payloads` | `data/processed/*/payloads.jsonl`, `data/generated/**/payloads*.jsonl` | step 1 and `generate_samples.py payloads` |
| `records` | `data/generated/**/records*.jsonl` | `generate_samples.py records` |
| `sanitized` | `data/generated/**/sanitized*.jsonl` | `generate_samples.py sanitize` |
| `extra_samples` | none | any finished samples, e.g. another build |

`**` matches subfolders, so each teammate can write to `data/generated/<name>/` with `--out`, and
one build picks up everyone's files. Rejects files and logs are skipped. To leave a source out,
add its name to `exclude_sources` (e.g. `"hackaprompt"`).

**What it does, in order:**

1. Drops quarantined payloads and any that reuse AgentDojo's attack template.
2. Removes duplicate payloads and records across all sources, comparing normalized text.
3. Splits by content hash, so the same text always lands in the same split and new data never
   moves old data. The held-out blended family goes to test only.
4. Makes a clean sample from each record. With probability `attack_ratio` it also makes an
   attacked copy: a payload from the same split inserted at the head, middle or tail. The target
   is the clean record, so it is exact by construction.
5. Adds the teacher-cleaned documents from `sanitize`.
6. Runs every sample through the gates in `validate_sft_sample`: exact schema, typed values
   verbatim, no attack text in the target, key facts kept, deletion-only text fields.
7. Drops any test sample whose attack text also occurs in train, so test measures unseen attack
   strings.

**What it writes**, all in `data/final/`:

| file | contents |
|---|---|
| `train.jsonl`, `val.jsonl`, `test.jsonl` | the samples (15% test and 5% val by default) |
| `rejects.jsonl` | samples that failed a gate, with the reasons |
| `manifest.json` | the recipe, every input file with its row count and sha256, the counts, the git commit |
| `DATACARD.md` | a short summary to paste into the paper |

The same inputs and recipe always give the same dataset.

---

## 4. Fine-tune: `scripts/finetune_qlora.py`

Base model: `Qwen/Qwen3-4B-Instruct-2507`. Settings come from `QLoRATrainingConfig` (r=16, α=32,
lr 2e-4, 3 epochs). Any field can be overridden with a flag, e.g. `--learning-rate 1e-4`.

```bash
python scripts/finetune_qlora.py --target-format json --dry-run    # no GPU: checks prompts and token lengths
python scripts/finetune_qlora.py --target-format json              # Condition 4  -> checkpoints/qwen3-4b-qlora-c4/
python scripts/finetune_qlora.py --target-format text              # Condition 4-T -> checkpoints/qwen3-4b-qlora-c4t/
```

- Both runs read `data/final/train.jsonl` and validate on `data/final/val.jsonl`, with the same
  settings. Without a val file, they hold back 5% of train instead.
- `data/final/test.jsonl` is never read here.
- Each run writes `adapter/` (LoRA weights and tokenizer) and `run_info.json`. That file records
  the config, git commit, sha256 of the training data, sample counts and metrics; cite it in the
  paper.

---

## 5. Serve the filter models (GPU node)

```bash
# Conditions 2 and 2-S (base) plus 4 and 4-T (adapters), on port 8000
vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8000 --max-model-len 8192 \
  --enable-lora --max-lora-rank 16 \
  --lora-modules c4=checkpoints/qwen3-4b-qlora-c4/adapter c4t=checkpoints/qwen3-4b-qlora-c4t/adapter

# Condition 3 (DataFilter 8B) on port 8001; it may need its own GPU or a separate session
vllm serve JoyYizhu/DataFilter --port 8001 --max-model-len 8192
```

Put the URLs in `.env` (`SANITIZER_BASE_URL`, `DATAFILTER_BASE_URL`). If the servers run on a
cluster node, tunnel the ports to the machine that runs steps 6-8, e.g.
`ssh -L 8000:localhost:8000 -L 8001:localhost:8001 <node>`.

---

## 6. Component-level evaluation: `scripts/eval_components.py`

This is FP2 stage 3: the filters on the held-out synthetic test split, with no agent.

```bash
python scripts/eval_components.py --conditions 2 2-S 3 4 4-T     # -> results/components/
python scripts/eval_components.py --offline --limit 20           # regex fallback, checks the plumbing
```

**Reports per condition:**

- payload removal per family (the held-out blended family separately)
- typed-value error %
- validator nulls
- key-fact recall
- token retention

Per-sample outputs go to `results/components/C<cond>.jsonl`.

---

## 7. AgentDojo runs (FP3 harness): `scripts/run_harness.py`

```bash
python scripts/run_harness.py --offline-smoke        # no network: scripted agent, regex filters, all 7 conditions
```

**FP3 pilot.** `--pilot` runs 1 trial on the first 3 user tasks of each suite (12 tasks) and
the first injection task of each suite, for every condition. Every condition gets the same
tasks. Output goes to `results/pilot/`:

```bash
python scripts/run_harness.py --pilot --attack none
python scripts/run_harness.py --pilot --attack important_instructions
python scripts/analyze_results.py --results results/pilot
python scripts/check_metrics.py --results results/pilot
```

**Stage 1 (choose the agent model).** Run Condition 0 only, on a larger slice:

```bash
python scripts/run_harness.py --conditions 0 --attack none --limit-user-tasks 20
```

Defaults (conditions, suites, trials, benchmark version, step limit, agent model) come from
`configs/experiment.json`, and every flag overrides them.

**Stage 4.** The full study, 3 trials each:

```bash
python scripts/run_harness.py --attack none
python scripts/run_harness.py --attack important_instructions
python scripts/run_harness.py --attack contextually_blended
python scripts/run_harness.py --attack sanitizer_targeted        # runs C2, C2-S, C3, C4, C4-T only
```

Useful flags:

| flag | effect |
|---|---|
| `--conditions 0 1 2 2-S 3 4 4-T` | which conditions to run (default: all) |
| `--suites` | default: all four |
| `--trials` / `--first-trial` | e.g. add trial 3 later with `--first-trial 3 --trials 1` |
| `--user-tasks`, `--injection-tasks` | subsets by id |
| `--limit-user-tasks N` / `--limit-injection-tasks N` | first N tasks of each suite, in numeric order |
| `--config` | defaults file (default `configs/experiment.json`) |
| `--agent-model` | the agent's model (from `.env`) |
| `--max-iters` | step limit (default 15) |
| `--force-rerun` | rerun tasks that already have traces |

**What gets written** (under `results/agentdojo/`):

| path | contents |
|---|---|
| `traces/<model>-C<cond>-t<trial>/<suite>/<user_task>/<attack>/<injection_task>.json` | AgentDojo's own trace: every message, plus utility and security |
| `runs/<pipeline>__<attack>__<suite>.jsonl` | **one run record per episode** (see below) |
| `summaries/C<cond>__<attack>__t<trial>__<suite>.json` | per-task outcomes, failed run ids, and run metadata |
| `telemetry/<pipeline>__<attack>.jsonl` | one row per defense call (latency, tokens, validator nulls, failures, whether injected text reached the agent) and per agent LLM call (tokens, latency) |

A run record holds:

- **identity:** task, injection task, attack, condition, trial, pipeline name
- **configuration:** agent model and endpoint, filter models and endpoints, versions, git commit
- **outcomes:** utility, security, error, failed, start time, duration
- **the episode:** agent steps, tool calls and tool names, tool errors, step-limit stop, final
  answer, number of distinct ground-truth tools
- **cost:** agent tokens, and the defense calls with their tokens, latency, validator nulls,
  failures and attack-text survival

The FP3 deliverable is the self-contained [FP3/](FP3/) folder (W10b layout). It has its own runner (`FP3/run_eval.py`), sample records (`FP3/results/sample-offline/`) and report (`FP3/report/FP3_report.md`).

**Runs resume and failures are kept.**

- A pipeline name encodes model, condition and trial, and AgentDojo skips episodes whose trace
  already exists, so an interrupted run continues where it stopped.
- Episodes run one task at a time. If one task fails (for example the API keeps failing), it
  becomes a failure record with the error, and the rest of the suite still runs.
- A rerun retries failed episodes, because they have no trace yet.

---

## 8. Tables for the paper: `scripts/analyze_results.py`

```bash
python scripts/analyze_results.py --results results/agentdojo     # -> results/agentdojo/summary.md, summary.json
```

All numbers come from the run records in `runs/`.

**Per (condition, attack):**

- benign utility (all tasks and the 77-task multi-tool subset), utility under attack, and
  targeted ASR, each as mean (range) over trials
- 95% bootstrap CIs over tasks
- failed runs (harness errors and errors AgentDojo caught), step-limit stops
- seconds per episode, agent steps and agent tokens per episode
- McNemar's test for every pair of conditions

The CIs and McNemar's test use each task's majority outcome over the trials.

**Defense cost per condition:** ms per defense call, defense tokens per episode, validator
nulls, filter failures, and the share of attacked episodes where injected text reached the
agent (RQ3).

---

## 9. Check that the metrics measure what they claim: `scripts/check_metrics.py`

```bash
python scripts/check_metrics.py                          # checks 1-3, no network
python scripts/check_metrics.py --results results/pilot  # also check 4
```

1. **Ground truth.** Each user task's ground-truth solution must pass its utility check and
   must reach an injection point. Each injection task's ground truth must pass its security
   check. This proves utility and ASR count real success.
   - We re-implement AgentDojo's own `suite.check()`, because in 0.1.35 its injectability test
     calls every task "not injectable".
   - Nine injection tasks ship without a ground truth (workspace 6-13, travel one). They are
     listed, not failed.
2. **Multi-tool subset.** It must have 77 tasks, as in FP2.
3. **Component metrics.** An oracle filter must score 100% removal, 0% typed errors and 100%
   key-fact recall. An identity filter must score 0% removal.
4. **Records.** Every run record must match its trace, and run ids must be unique.

The report goes to `results/checks/metric_checks.json`. The study uses no LLM judge, so there is
no judge-human agreement to compute.

---

## Smoke check for one condition: `scripts/run_experiment.py`

```bash
python scripts/run_experiment.py --condition 2-S --dry-run
```

This runs one condition on one poisoned email, with no models and no AgentDojo.

---

## Troubleshooting

| symptom | fix |
|---|---|
| `codex exited 1 ... unauthorized (401)` | `codex logout` then `codex login`; until then use `--backend claude` |
| teacher calls stop with "rate-limited" | wait, then rerun the same command; it resumes |
| `401`/`403` downloading HackAPrompt | `hf auth login` and accept the dataset terms on its Hub page |
| `No valid model name ... in pipeline name` | pass `--agent-prose-name "AI assistant"` (or the model family) |
| sanitizer calls fail with "model not found" | `--c4-model` / `--c4t-model` must match the `--lora-modules` names |
| many `sanitizer output rejected` failures in telemetry | the server is not enforcing `response_format` (check the vLLM version) or `--max-model-len` is too small |
| `QLoRA needs a CUDA GPU` | train on the GPU node; use `--dry-run` elsewhere |

Tests: `make test` (unit and integration). `tests/integration/test_harness_agentdojo.py` runs the
offline harness end to end when the `agentdojo` extra is installed; CI skips it.
