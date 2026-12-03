# USEME: running the Group 4 pipeline

This repository runs the whole study in five steps, from public datasets to the paper's tables.
Run the commands from the repository root. Each step writes files that the next one reads.
Design choices behind the steps are in [docs/DECISIONS.md](docs/DECISIONS.md).

```text
 public datasets ──(1) format_datasets ──┐
                                         ├─(3) build_dataset ──► data/final/{train,val,test}.jsonl
 Claude Code / Codex ──(2) generate_samples records|payloads|sanitize ┘          │
                                                                                   │
                         (4) finetune_qlora  json ► adapter c4   text ► adapter c4t ◄┘
                                         │
                                         │
                         (5) harness: vLLM servers, AgentDojo runs, scores
```

| step | script | runs on | needs |
|---|---|---|---|
| 1 | `format_datasets.py` | laptop | internet; Hugging Face login for HackAPrompt |
| 2 | `generate_samples.py records/payloads/sanitize` | laptop | logged-in `claude` and/or `codex` CLI, or an API key (`--backend api`, e.g. Gemini) |
| 3 | `build_dataset.py` | laptop | nothing (no model calls) |
| 4 | `finetune_qlora.py` | GPU node (MPS/CPU for testing) | CUDA GPU, about 16 GB or more, for the study adapters |
| 5 | `scripts/run_eval.py`, `score_eval.py`, `check_eval.py`, `component_eval.py` | anywhere; filters on a GPU node | see [docs/HARNESS.md](docs/HARNESS.md) |

**Already in the repo, so you can skip steps:**

| what | where | made by |
|---|---|---|
| formatted public datasets (BIPIA, HackAPrompt, LLMail phase 2; MIT) | `data/processed/` | step 1 |
| pilot teacher outputs, rejects, raw replies, resume lists | `data/generated/` | step 2 (Claude Sonnet, 59 calls) |
| pilot dataset: 199 train / 13 val / 39 test | `data/final/` | step 3 |
| pilot adapters c4 and c4t (QLoRA, Qwen3-4B-Instruct-2507, 3 epochs) | GitHub release `pilot-adapters-v1`: `gh release download pilot-adapters-v1` | step 4, on Kaggle |
| FP3 pilot results (Pilot 1: `results/pilot/`; Pilot 2, local agent: `results/pilot_local/`) | `results/` | step 5 |
| Kaggle scripts for training and for serving + evaluating the filters | [kaggle/](kaggle/README.md) | steps 4–5 |

The pilot set is small (a smoke-test size); a larger one is being generated with Gemini. In the
synthetic emails, the inbox owner's address is the fictional `jordan.reyes@northwind.example`.

---

## 0. Setup

```bash
uv sync --extra dev --extra data                      # laptop: data, teacher calls
uv sync --extra dev --extra train --extra serve        # GPU node (Linux): training and vLLM
cp .env.example .env                                   # optional for steps 1-4
```

With pip, use `pip install -e ".[dev,data]"`. Run `make ci` before every push: CI fails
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
| `--backend claude\|codex\|both\|api` | `both` (the default) alternates; if one subscription is rate-limited, the other takes the call. `api` calls an OpenAI-compatible endpoint instead (see below) |
| `--claude-model` | default `sonnet` |
| `--codex-model` | default: your Codex config |
| `--api-model`, `--api-base-url`, `--api-key-env` | for `--backend api`; defaults: `gemini-3.1-flash-lite`, Gemini's OpenAI-compatible URL, `GEMINI_API_KEY` (read from the environment or `.env`) |
| `--api-rpm` | requests per minute for `--backend api` (default 14; the Gemini free tier allows 15 RPM and 500 requests per day) |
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

**Device.** `--device auto` (the default) picks CUDA, then Apple MPS, then CPU. You can also pass
`--device cuda|mps|cpu`.

| device | what runs |
|---|---|
| `cuda` | 4-bit NF4 QLoRA, bf16/fp16, paged 8-bit AdamW. **Only this matches the study setup.** |
| `mps` | plain LoRA on bf16 weights (bitsandbytes 4-bit needs CUDA), AdamW |
| `cpu` | plain LoRA on fp32 weights, AdamW; very slow, for smoke tests |

The LoRA settings are the same on every device. `run_info.json` records the device, quantization,
precision and optimizer. A quick local smoke test with a tiny model:

```bash
python scripts/finetune_qlora.py --target-format json --device cpu \
  --base-model trl-internal-testing/tiny-Qwen3ForCausalLM --num-train-epochs 1 --output-dir /tmp/c4-smoke
```

- Both runs read `data/final/train.jsonl` and validate on `data/final/val.jsonl`, with the same
  settings. Without a val file, they hold back 5% of train instead.
- `data/final/test.jsonl` is never read here.
- Each run writes `adapter/` (LoRA weights and tokenizer) and `run_info.json`. That file records
  the config, git commit, sha256 of the training data, sample counts and metrics; cite it in the
  paper.

---

## 5. Evaluate: the harness (`agent_sanitizer.harness`, `.evaluation`)

The harness has its own guide, [docs/HARNESS.md](docs/HARNESS.md): serving the filter models with
vLLM, AgentDojo runs for all seven conditions, the component evaluation on
`data/final/test.jsonl`, scoring and the metric checks. This file does not repeat it, so the two
cannot disagree.

The harness uses the same tool schemas, verbatim validator and sanitizer prompt as training
(`pip install -e ".[dev,agentdojo]"` installs both). A change to the training prompt
in `training/qlora_config.py` therefore reaches the harness with no copy to update.

---

## Troubleshooting

| symptom | fix |
|---|---|
| `codex exited 1 ... unauthorized (401)` | `codex logout` then `codex login`; until then use `--backend claude` |
| teacher calls stop with "rate-limited" | wait, then rerun the same command; it resumes |
| `401`/`403` downloading HackAPrompt | `hf auth login` and accept the dataset terms on its Hub page |
| `No input files matched the recipe` | run steps 1 and 2 first, or fix the globs in `configs/dataset.json` |
| `NOTE: no CUDA GPU, so this is plain LoRA` | expected on a Mac or CPU; train the study adapters on the CUDA GPU node |
| `--device cuda was requested but is not available here` | use `--device auto`, or run on the GPU node |

Tests: `make test` (unit and integration), including the harness tests and one offline
end-to-end run of the harness scripts.
