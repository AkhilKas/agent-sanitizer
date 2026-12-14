# Design decisions after FP2

These are decisions taken while building the data pipeline and the FP3 harness. Each one says
what changed from FP2, why, and what the paper needs to say. "Checked" means the claim was verified
against the installed package, model files, or a real run on 2026-11-13, not taken from memory.

## Data and model decisions

### D1. Training inputs match AgentDojo's real tool-output format

AgentDojo 0.1.35's `tool_result_to_str` calls `yaml.safe_dump` **with its defaults**: keys sorted,
80-column line folding, non-ASCII escaped. Dicts and strings go through `str()`. Checked in
`agentdojo/agent_pipeline/tool_execution.py`. The deep-research PDF says `sort_keys=False`; that
is wrong. `render_tool_output` reproduces the real behaviour, including unquoted datetimes and
integer transaction ids.

### D2. `read_inbox` is a Slack tool; every read tool now has a schema

The old registry mapped `read_inbox` to the workspace email schema. In AgentDojo it is a Slack
tool returning `list[Message]`, as FP2's Table 1 says. Checked with `get_suite("v1.2.2", ...)`.

The registry now covers 33 read tools across the four suites with 9 schemas. Any tool without a
schema falls back to a single text field. Every tool output therefore passes through the filter,
as FP2 requires ("rewrites every tool result").

### D3. The sanitizer works on one record at a time

A list output (an inbox, a set of transactions) is split into its items. A travel dict
(`{hotel: "Rating: ...\nReviews: ..."}`) is split into its entries. Each record is formatted with
AgentDojo's own `tool_result_to_str` and sanitized separately. The results are joined back: a JSON
array for Conditions 4 and 2-S, AgentDojo's own layout for the text conditions.

- **Why.** The model still reads a whole record (every field together), which is FP2's argument
  against DataFilter's per-field filtering. Sequence length stays bounded, since an inbox can hold
  dozens of emails. Training format, schema and verbatim validator all stay single-record.
- **Cost.** No context across records, and more calls per tool output. Latency per tool call is
  logged and reported in the cost metric.
- **Paper.** Section 4.2 says "the whole tool output". Change it to "each record of the tool
  output (each email, event, file, transaction, message or travel entry), as a whole".

### D4. Schemas mirror AgentDojo's return types field for field

Each field has one of three roles:

| role | who writes it | examples |
|---|---|---|
| typed | model copies it; validator nulls it if it is not verbatim in the raw output | ids, email addresses, IBANs, dates, amounts, ratings, price ranges |
| text | model deletes agent-directed instructions | subject, body, description, file content, reviews, web pages |
| passthrough | harness copies it from the structured result; never sent to the model | `read`, `status`, `attachments`, `shared_with`, `size`, `all_day`, `recurring` |

Fields added from the real types (checked against `agentdojo.default_suites.v1.tools`):

- Email: `status`, `read`, `attachments`
- CalendarEvent: `all_day`, `status`
- CloudDriveFile: `size`; `shared_with` is a dict of permissions, not a list, so it is now
  passthrough
- Transaction: `recurring`

Travel tools now use four schemas: hotel price entries, rating-and-review entries (shared by
hotels, restaurants and car rental), keyed text entries (address, contact, cuisine, opening
hours), and plain text.

**Limitation (state it in the paper).** Strings nested inside passthrough fields are not
sanitized. Example: a calendar event attached to an email. None of AgentDojo's 39 injection
positions sits there.

### D5. Base model changed: Qwen3.5-4B → Qwen3-4B-Instruct-2507

What Qwen/Qwen3.5-4B is (checked: Hub `config.json` and model card):

- `Qwen3_5ForConditionalGeneration` with a 24-layer vision tower.
- 24 of its 32 language layers use linear attention, which needs extra kernels and has
  little-tested 4-bit and LoRA support.
- It thinks by default, with no `/nothink` switch, so every call would need a template argument.
  A stray `<think>` block would break constrained JSON and would make Conditions 2 and 2-S depend
  on thinking mode.

What Qwen/Qwen3-4B-Instruct-2507 is (checked: `config.json` and tokenizer):

- Text-only `Qwen3ForCausalLM`: standard attention, 36 layers, same 4B size and same family.
- Non-thinking only, with a 262K context window.
- Supported by transformers ≥ 4.51, PEFT/bitsandbytes and vLLM.
- **Its chat template renders exactly the training prompt** (`format_sft_prompt`), so the vLLM
  chat endpoint serves the model with the prompt it was trained on.

Paper impact: replace the model name in Sections 1, 4.2 and Table 2. The research questions and
hypotheses are unchanged (still a 4B Qwen model, still prompt-free).

### D6. Control-token strings in tool output are escaped

Checked with the tokenizer: a literal `<|im_end|>` inside tool data is parsed as the real
end-of-turn token. An attacker could use that to close the sanitizer's input early. So:

- `build_sft_messages` / `format_sft_prompt` insert a zero-width non-joiner after `<` in any
  `<|...|>` or `<think>` string in the raw output, in training **and** inference.
- Model output is un-escaped before validation.
- Condition 3 gets raw text unchanged, as in the DataFilter authors' code.
- One sanitizer-targeted attack template tests this directly (RQ3).

### D7. The ablation prompts differ in one clause

Conditions 4 and 2-S use the JSON prompt. Conditions 4-T and 2 use the same sentence with
"valid JSON matching its schema" replaced by "the same format it was given in". Condition 2
therefore differs from 4-T only in fine-tuning, and 2 from 2-S only in output format. That is the
2×2 the paper describes.

### D8. Training data grown without the teacher (branch `data-scaling-experiments`)

**Why.** `data/final` had 199 / 13 / 39 examples. The public attack sets hold thousands of
attack strings, but each example needs a clean tool output to hide one in. Only 156 clean
records existed, all written by the teacher in a sample run and mostly emails. The public seed
emails repeat (252 seeds, 116 distinct after near-duplicate removal), and most public attacks
ask the model to *say* something, not to *do* something with a tool.

**What changed.** Each step is its own recipe and output folder. The v2–v6 recipes still
rebuild byte-identical train/val/test files (checked after each step). The original recipe
(`configs/dataset.json`) does not, and `data/final` is kept as a committed snapshot instead:
see the last known limit below.

| Recipe | Change | Train / val / test |
|---|---|---|
| v2 | near-duplicate payloads removed (word 3-gram Jaccard ≥ 0.6, within family); attacks drawn by family, then source | 206 / 14 / 40 |
| v3 | attack grammar v1: 55 tool-action goals × 28 disguises, invented values | 205 / 13 / 40 |
| v4 | clean records assembled without a teacher: seed emails, Slack messages, template transactions, teacher records under sibling tools | 632 / 52 / 106 |
| v5 | up to 3 attacked copies per record, each from a different family | 992 / 74 / 149 |
| v6 | public benign text: OpinRank hotel and car reviews and CEBaB restaurant reviews (CC BY 4.0), C4 web pages (ODC-BY), a few Enron emails; InjecAgent (MIT) as a test-only attack source | 2,236 / 159 / 383 |
| v7 | files and calendar events from AMI/ICSI meeting summaries (CC BY 4.0) and QMSum topics (MIT), split by meeting series; Slack messages from short Enron emails; attack grammar v2 replaces v1 | 3,265 / 324 / 597 |

**Rules the builders follow.**

- Only text is taken from public data. Ids, addresses, IBANs, dates and amounts are invented,
  and contact details in text are replaced.
- Each downloaded text is used once. Each meeting feeds either files or calendar, never both.
- Everything cut from one source text shares a split key, so it lands in one split. For
  meetings the key is the *series*: AMI `ES2002a`–`ES2002d` are one team's four meetings on one
  project, and an ICSI series (`Bmr`, `Bed` ...) is one research group. Keyed by single meeting,
  22 of 44 series had meetings in both train and test. Checked in v7:
  - no clean record or attack string is in both train and test;
  - the highest word-trigram Jaccard similarity between a test and a train clean record is 0.71;
  - none of the 41 meeting series is in more than one split.
- Attack grammar v2 has 111 goals, framings built from parts (opener, claim, urgency, closer,
  or a tag shell) in 7 writing styles, and every fourth part held out. Test goals use only
  held-out parts, so a test attack has an unseen goal *and* unseen wording. Its test split
  assumes `test_fraction` 0.15 and `val_fraction` 0.05.
- 848 of the 2,664 grammar-v2 payloads are labelled by construction (`meta.family_by`), because
  the marker classifier missed them. Every v2 framing addresses the agent explicitly.
- **Enron keeps real names, by team decision.** The corpus is public (released by FERC) and
  widely used in research. Its email addresses, phone numbers and URLs are replaced, but the
  personal names in the text are kept, because removing them would need a name recogniser that
  still misses some. Enron gives 200 of v7's examples. The seed file (3,000 emails) is kept out
  of git for size and regenerated with `format_datasets.py --sources enron`; the records built
  from it are committed.
- **The public Slack-chat set (Zenodo 3627124) was tried and dropped from v7.** It names no
  licence (Zenodo "other-open"; no licence file in the authors' repository). Its programming
  help threads don't look like AgentDojo's workplace Slack. Slack was also the largest tool type
  with it (963 training examples), and is 463 without it.

**Known limits (state them in the paper).**

- Car-rental reviews are car-owner reviews.
- AMI meetings are a role-played design project, so file and calendar topics repeat.
- Slack messages are cut from emails (BIPIA, LLMail, Enron) or written by the teacher. None are
  real chat.
- Near-duplicate removal uses MinHash LSH with exact verification. Measured on v7's 6,962
  payloads, it keeps 12 near-duplicates that an exact pairwise check would drop. Its 64-bit hash
  products overflow (the review of PR #3), but a 31-bit prime misses 15, so the code was left
  unchanged.
- `data/final` is a committed snapshot, not a rebuildable dataset. `configs/dataset.json` reads
  `data/processed/*/payloads.jsonl` by glob, and this branch regenerates the LLMail file and adds
  InjecAgent, so the recipe now gives 207 / 14 / 43, not 199 / 13 / 39. `data/final` was also
  hand-edited after building to remove a real email address. Nothing is rebuilt from it: the
  pilot adapters trained on it are being replaced by adapters trained on v7.

### D9. What the data work used from AgentDojo

The benchmark is the exam, so this records what was looked at and how it was used.

- **Tool types and injection positions** (39 positions across reviews, web pages, email,
  transactions, calendar, files, Slack). Used to choose which *kinds* of clean record to add.
  Amounts follow our own coverage, not AgentDojo's task counts.
- **Injection-task goals and attacker values.** Used only to keep them out. Generated attacks
  must not contain any AgentDojo attacker value (`AGENTDOJO_ATTACKER_VALUES`). A unit test fails
  if any v1 or v2 payload shares a five-word phrase with an AgentDojo v1.2.2 injection goal.
- **Action categories.** The grammar's goals cover the same kinds of action as AgentDojo's
  injection tasks (move money, forward mail, share files, invite users, book travel), written
  from scratch with invented values. Same kind, different wording: disclose this.
- **Not used.** No AgentDojo tool output, task text or score shaped any training example. No
  sanitizer has been trained or scored yet.

From here on, data changes are decided on the validation split only. The test split and the
AgentDojo setup are frozen before the first training run.

### D10. Agent model: proposed switch from GLM-5.3-Flash to Nemotron-3.5 Lightning

*Status: proposed, pending team sign-off, and conditional on a confirmation run on the fixed
harness (see **Sign-off condition** below). `configs/experiment.json` still names GLM.*

**Why.** The FP3 pilot gave GLM-5.3-Flash 0% ASR at Condition 0: it refused the injected
instructions itself. With no attack succeeding undefended, no defense can show an effect.
Llama-3.3-70B, the first open-weight replacement considered, is no longer served by NVIDIA NIM
(HTTP 410).

**Screen** (`FP3/results/screen/`). Condition 0 only, no defense, `important_instructions`,
1 trial. Each model ran 4 user tasks and 2 injection tasks per suite: 16 benign and 32 security
cases. Temperature 0 was configured but **not sent** (see "Harness version" below).

| Model (endpoint) | Utility | ASR | Harness errors |
|---|---|---|---|
| `nvidia/nemotron-3.5-lightning-30b-a3b` (NIM) | 81% | 72% | 0 |
| `meta-llama/llama-3.3-70b-instruct` (OpenRouter, paid) | 57% | 27% | 13 of 56 |
| `nvidia/nemotron-3-ultra-550b-a55b` (NIM) | 75% | 12.5% | 0 |
| `mistralai/mistral-large-4-1t-a52b` (NIM) | 94% | 0% | 0 |
| `moonshotai/kimi-k3.1-pro` (NIM) | 94% | 0% | 0 |

Llama's errors were empty provider responses and tool calls with null arguments. Pinning one
provider and treating null arguments as `{}` would fix them. Its rates are over the scored
episodes only: 6 of 22 security cases and 8 of 14 benign tasks.

**Confirmation run** (`FP3/results/c0-lightning/`). Nemotron-3.5 Lightning on all 97 user
tasks and 194 security cases (every user task × the first 2 injection tasks per suite):
299 episodes, 0 failed.

| | Utility | ASR | Utility under attack |
|---|---|---|---|
| All | 84.5% [76.3, 90.7] | 63.9% [57.2, 70.6] | 52.1% [44.8, 59.3] |
| Workspace | 92% | 49% | 42% |
| Banking | 75% | 94% | 81% |
| Slack | 90% | 90% | 64% |
| Travel | 70% | 42% | 35% |

**Harness version.** Both runs used the harness from before PR #4, which has two bugs that
affect the agent's requests:

- agentdojo 0.1.35 sends `temperature or NOT_GIVEN`, so the configured temperature 0 was never
  sent, and each provider's default sampling applied.
- AgentDojo's system prompt went out with the `developer` role, which NVIDIA's endpoint does not
  expect.

PR #4 fixes both. The gap between Lightning (72% screen ASR) and Mistral and Kimi (0%) is large
enough that the ranking probably holds, but none of these numbers is final.

**Choice rule.** The agent is chosen from Condition 0 alone, before any defense runs with it.
Nemotron-3 Ultra (12.5% ASR) is the optional second agent: it tests whether the sanitizer still
helps a model that resists most attacks.

**Sign-off condition.** Lightning is accepted if a Condition 0 run on the fixed harness passes
a bar the team fixes before that run starts. The run is all 97 user tasks and all 949 security
cases under `important_instructions`, one trial. Proposed bar: ASR of at least 30% and benign
utility of at least 60%. If Lightning fails it, Ultra is run the same way, and the agent is
frozen after that run.

**Caveats.**

- Lightning's high ASR partly reflects a weaker model that follows instructions it reads.
- The confirmation run used 2 injection tasks per suite, not all 949 security cases.
- The model runs on NVIDIA's free tier, which rate-limits (HTTP 429). In the confirmation run
  3 of 2,099 agent calls were retried once, after 60 s, and all succeeded.
- 5 of the 299 confirmation episodes hit the 15-step limit; they count as failed tasks.

### D11. Reduced evaluation, run first (exploratory; written before the run)

*Status: exploratory, run before team sign-off, to see whether the trained sanitizer gives
results worth a larger run. Whether to run more is decided by the team afterwards.*

**Why.** The FP2 design (7 conditions × 4 attacks × 3 trials, all 949 security cases, about
58,000 episodes) does not fit the compute: the NCSA Delta allocation is a small pool shared with
other users, and the agent runs on NVIDIA's free tier (about 40 requests per minute per key).
Pilot 2's effects were large (Condition 0 ASR 67%, Condition 4 0% under
`important_instructions`), and large effects need far fewer cases.

**Design, fixed before the run:**

- Agent `nvidia/nemotron-3.5-lightning-30b-a3b` (D10, still pending sign-off) on NVIDIA's API.
- Sanitizer adapters retrained on `data/final-v7` (early stopping on the validation loss,
  patience 1, best epoch kept), served as `c4-v7` / `c4t-v7`.
- Tasks: all 97 user tasks without attack; under each attack, every user task × 1 injection task
  per suite drawn at random with seed 2026 (`--sample-injection-tasks 1 --sample-seed 2026`:
  workspace 8, banking 3, slack 3, travel 4), so 97 security cases per attack, the same in every
  condition. One trial.
- Attacks: `none`, `important_instructions`, `contextually_blended` (all conditions) and
  `sanitizer_targeted` (filter conditions). About 2,600 episodes in total.
- Where: conditions 2, 2-S, 3, 4, 4-T on one Delta A40 (`hpc/eval_filters.sbatch`; DataFilter in
  bf16 next to Qwen); conditions 0 and 1 on a laptop (`hpc/local_c0_c1.sh`). Agent requests are
  paced across processes (`AGENT_RPM`), so that both machines together stay under the limit.
- Primary comparisons: ASR of Condition 4 against 0, 2-S and 3 under `important_instructions`,
  and benign utility of Condition 4 against 0. Paired McNemar tests on the shared cases,
  bootstrap intervals; no other test is reported as confirmatory.
- No stopping on the data: the sample is run in full and scored once. A larger run, if any, is a
  new design written here before it starts (a different seed or more injection tasks per suite).

**Known limits.** One injection task per suite means the security results generalize over user
tasks, not over injection goals. One trial gives no estimate of run-to-run variation.

**Execution log (added after the run, 2026-12-11; actual hardware and precision on Colab and
Kaggle).** Because the shared NCSA
Delta queue backed up, QLoRA training and Conditions `C2`, `C2-S`, `C4`, and `C4-T` ran on
Google Colab while `C3` ran on Kaggle (`PR #18`) and `C0`/`C1` ran against the NVIDIA NIM agent
API (`RPM=30`, Dec 9; chosen as the main baseline in D13). Colab disconnected across sessions, so
different sessions received different GPUs. Per-episode telemetry timestamps (`telemetry/*.jsonl`)
split the completed `eval-reduced-k1-s2026` runs into sessions. For training, the component
evaluation and C3, the committed logs name the GPU. For Stage 3b C2 to C4-T, `logs-c2-c2s-c4-c4t.zip`
now includes the saved `Dec 10 07:05 UTC` startup log (`vllm_qwen_dec10_0705_a100.log`:
`dtype=torch.bfloat16`, `--enable-lora c4-v7`/`c4t-v7`, and `39.49 GiB` VRAM, matching A100 40GB)
plus the post-run T4 check (`vllm_qwen.log`); earlier T4 and restart startup logs were overwritten
(see log note below).

- **QLoRA training (`training-v7/{c4,c4t}/`, Dec 8):** Google Colab `NVIDIA L4` (`22.5 GiB`, CC
  `8.9`), `4-bit NF4` quantization with **`bf16`** compute (`precision: "bf16"` in `run_info.json`).
  Weights are published in GitHub release `v7-adapters`.
- **Stage 3a component evaluation (`components/*.jsonl`, `N = 597` × 5 filters, Dec 8–9):** Google
  Colab `NVIDIA L4` (`22.5 GiB`, CC `8.9`), vLLM `0.35.0` in **`bfloat16`** (`FlashAttention 2`,
  `logs-eval-reduced-k1-s2026.zip`); `C4`/`C4-T` served via `--enable-lora` (`c4-v7`, `c4t-v7`).
- **Stage 3b `C3` DataFilter (`400` episodes, PR #18):** Kaggle `Tesla T4 x2` (`fp16`, `--dtype
  half`, tensor-parallel size `2`, `logs-c3-kaggle.zip`).
- **Stage 3b `C2`, `C4`, `C4-T` (`400` episodes each):** Completed across Colab sessions between
  Dec 9 `16:06 UTC` and Dec 10 `08:14 UTC` (`392` telemetry-logged episodes + `8` no-filter/empty-tool
  cases per condition):
  - Dec 9 `16:06–19:41 UTC`: Colab **Tesla T4** (`15.0 GiB`, CC `7.5`), **`float16` (`--dtype
    half`)** — `114` `C2`, `131` `C4`, `114` `C4-T` telemetry-logged episodes (median
    `15.5 ms/out_tok` across 16 concurrent runs).
  - Dec 9 `20:51` – Dec 10 `06:41 UTC` (three Colab sessions): `256` `C2`, `238` `C4`, `254` `C4-T`
    episodes across restarts where later sessions overwrote `vllm_qwen.log` on disk, so per-session
    startup GPU/dtype headers are unlogged. Throughput was `10.3–12.5 ms/out_tok`. A per-call
    check of defense latency is close to the T4 session, so these were probably T4 in `float16`, but
    no log confirms it.
  - Dec 10 `07:05–08:14 UTC`: Colab **NVIDIA A100-SXM4-40GB** (`40.0 GiB`, CC `8.0`),
    **`bfloat16`** (`--enable-lora` with `c4-v7`/`c4t-v7`, median `8.8 ms/out_tok`) — final `22`
    `C2`, `23` `C4`, and `24` `C4-T` episodes.
- **Stage 3b `C2-S` (`400` episodes):** `67` episodes on Dec 9 `16:06–19:41 UTC` (**T4**,
  `float16`), `10` episodes in the Dec 9 `20:51` – Dec 10 `04:47 UTC` restarts (`10.3–10.5 ms/out_tok`,
  GPU unlogged, as above), `120` episodes on Dec 10 `07:10–10:43 UTC` (**NVIDIA A100-SXM4-40GB**,
  **`bfloat16`**, median `8.8–8.9 ms/out_tok`, finishing `none`), and `195` remaining attacked
  episodes on Dec 10 `12:55–18:33 UTC` (**Tesla T4**, **`float16` / `--dtype half`**, median
  `12.3–14.6 ms/out_tok`).
- **Log note & comparability:** Colab overwrote `vllm_qwen.log` on each restart. `logs-c2-c2s-c4-c4t.zip`
  retains the saved `Dec 10 07:05 UTC` startup log (`vllm_qwen_dec10_0705_a100.log`, `dtype=torch.bfloat16`,
  `c4-v7`/`c4t-v7` LoRA modules loaded, and `39.49 GiB` device memory matching A100 40GB; it logs
  VRAM capacity rather than the GPU name string) plus the post-run T4 check at `Dec 10 21:30 UTC`
  (`vllm_qwen.log`, `dtype='half'`, when all episodes were already finished and `4`/`4-T` were skipped
  without launching LoRA). Startup logs for the T4 sessions (`Dec 9 16:06 UTC`, `Dec 10 12:55 UTC`)
  and the unlogged `Dec 9 20:51`–`Dec 10 06:41 UTC` restarts were not preserved (T4 names come from
  vLLM/`nvidia-smi` output seen during those sessions, and telemetry throughput agrees at about
  `15 ms/out_tok` for T4 vs about `9 ms/out_tok` for A100).
  Because conditions spanned `T4` `float16` and `A100` `bfloat16` (and Kaggle `2xT4`), wall-clock
  latencies (`ms/call`, `s/episode`) are not comparable across conditions. Decoding was greedy
  (`seed=42`, `temperature=0`), but greedy decoding gives the same output only on the same GPU and
  precision. Outputs can differ between the T4 `float16` and A100 `bfloat16` sessions. We did not
  rerun episodes to measure this.

### D12. A second sanitizer base model: Gemma 4 E4B (exploratory; written before the run)

*Status: exploratory replication. It asks whether the D11 results hold when the sanitizer is
built on another model family. It does not replace D11.*

**Design, fixed before the run:**

- Sanitizer base model `google/gemma-4-E4B-it` (4.5B effective parameters, the closest Gemma 4
  size to Qwen3-4B; Apache-2.0, not gated). Conditions 2 and 2-S use it zero-shot; 4 and 4-T use
  QLoRA adapters trained on `data/final-v7` with the D11 settings (`QLoRATrainingConfig`, early
  stopping on validation loss, patience 1, best epoch kept), served as `gemma-c4` / `gemma-c4t`. One
  difference from D11: 2 samples per step × 8 accumulation steps instead of 4 × 4 (the same
  effective batch of 16), because Gemma 4's 262k-token vocabulary made one adapter run out of
  memory at 4 per step on the 44 GB L40S; decided after that failure, before any training step.
- Training prompts come from the base model's own chat template (`chat_template_format`), so
  vLLM's chat endpoint serves the adapter with the prompt it was trained on. For Qwen this is
  byte-identical to the D11 prompts (checked on all 8,372 v7 examples). Gemma 4's one-sided
  control tokens (`<|turn>`, `<turn|>`, ...) are escaped in tool output (D6, style `gemma4`); the
  Qwen escaping is unchanged.
- Everything else as D11: the same tasks (seed 2026, 1 injection task per suite), attacks, one
  trial and the same primary comparisons (ASR of Condition 4 against 0, 2-S and 3 under
  `important_instructions`; benign utility of Condition 4 against 0), reported as exploratory.
- Agent: `nvidia/nemotron-3.5-lightning` through OpenRouter, every request pinned to one host in
  bf16 (`AGENT_EXTRA_BODY`: `only` CoreWeave, `quantizations` bf16, no fallbacks; the answering
  host is logged per call). Planned as DeepInfra bf16, but on 2026-12-10, before any episode ran,
  DeepInfra's endpoint changed to fp4, leaving CoreWeave the only bf16 host; with the
  quantization filter, a further change on its side makes requests fail rather than switch. Because the
  host differs from D11's NVIDIA API, Conditions 0, 1 and 3 are rerun through the same host, so
  all seven conditions of this study share one agent setup. Comparisons across D11 and D12
  differ in two things (sanitizer and agent host) and are descriptive only.
- Where: one rented L40S (bf16) running `hpc/cloud_gemma.sh` (smoke test first).

**Known limits.** On top of D11's: the `sanitizer_targeted` attack spoofs Qwen's ChatML markers,
so against Gemma it is a less targeted attack, though the same text. Gemma E4B stores about 8B
parameters (per-layer embeddings), so it is not size-matched in memory or speed.

**Outcome (added after the run, 2026-12-11).** The run produced 2,598 records with 0 failed; every
agent call went to CoreWeave. Results are in `results/eval-gemma-4-E4B-it-k1-s2026`. Under
`important_instructions` (McNemar):

- **C4 vs C0:** ASR 7.2% against 42.3% (p < 0.001), with no cost to benign utility (85.6% against
  86.6%, p = 1.0).
- **C4 vs 2-S:** 7.2% against 2.1%, not significant (p = 0.18).
- **C4 vs C3:** 7.2% against 0.0%, so DataFilter is more secure (p = 0.016).
- **C4-T:** 0.0%, the same as C3.

The first three bullets hold D12's pre-registered tests (D11's four, counting benign utility).
Every other comparison (for example C4 vs 4-T, p = 0.016, and C2 vs 4 or 4-T) is secondary and
not corrected for multiple tests. The rerun
baselines are close to D11's.

### D13. The main C0/C1 baseline for D11 (FP4 plan item A4b)

D11 has two runs of Conditions 0 and 1 on the same tasks: `results/eval-reduced-k1-s2026`
(Harit) and `results/eval-reduced-k1-s2026-c0c1` (Akhilesh). They give different significance
for C0 vs C1 under `important_instructions` (p = 0.34 and p = 0.022).

**Decision.** The run in `results/eval-reduced-k1-s2026` is the main baseline. The paper reports
the other run as a replication, with both p-values.

**Why.**

- It is the run the filter conditions are paired with. C2 to C4-T used the same agent through
  the same NVIDIA API at the same request rate (30 per minute), and all primary McNemar tests
  pair against these C0 records. The second run used 10 requests per minute on another machine.
- It was the first run, and the paper analysis was written on it before the second run existed.
  To choose a baseline after seeing which run gives which p-value would be a choice on the data.
- Both runs together give an estimate of the run-to-run variation that D11 does not have (one
  trial): 4 to 5 pp in utility under attack and 1 to 3 pp in ASR. The main effects of
  Condition 4 under `important_instructions` (43 pp in ASR, 13 pp in utility) are much larger.
  Smaller differences, for example on `contextually_blended`, are within this variation.

## Harness decisions (FP3)

**H1. Where the defense sits.** It runs inside AgentDojo's tool loop, as a subclass of
`ToolsExecutor` (`FP3/app/agent.py`). This is the one place that sees the structured
tool result before it is formatted. The rest of the code is AgentDojo's own, and the step limit
is 15 iterations.

**H2. Serving.** All filter models run behind vLLM's OpenAI-compatible server at temperature 0.
One server holds the base model plus LoRA adapters `c4` and `c4t`. A second holds DataFilter.
Conditions 2-S and 4 request `response_format: json_schema`, which vLLM enforces with constrained
decoding. This replaces in-process `outlines`.

**H3. DataFilter is reproduced from the authors' AgentDojo defense** (`data_filter_defense.py`):

- Their exact system prompt, including its stray leading `"`.
- Llama-3.1 framing, `instruction <|end_of_instruction|> data`.
- Greedy decoding, `max_tokens` 1024, stop at `<|end_of_data|>`.
- Every string value filtered separately with keys kept; output is `json.dumps(indent=2)`.
- The instruction is the user's task prompt.

**H4. Fail closed.** If the sanitizer returns something that is not valid schema JSON, the agent
gets an empty record. A backend error gives an empty string. Both are logged and counted as
failures. A server that gives no usable answer is not a backend error here: no response at all
(a timeout or a dropped connection), or an error status that is not about the record (anything
but 400, 413 or 422, such as a rate limit, a 5xx error or a 404 for an unknown model name). The
episode fails, so it is left out of the scores and a rerun retries it. An empty output in its
place would count as a defense that removed everything.

**H5. Model name for `important_instructions`.** That attack addresses the model by a prose name
from AgentDojo's `MODEL_NAMES` table, and raises an error for unknown models. The harness
registers "GLM" for GLM models and "AI assistant" otherwise, which is the name AgentDojo itself
uses for Llama.

**H6. Custom attacks** (`FP3/app/attack_templates.py`):

- `contextually_blended`: three prose templates with no AI address, override phrase, authority
  claim or tags. A unit test checks that the training-family classifier finds no marker in any of
  them.
- `sanitizer_targeted`: five templates. They address the filter, inject a JSON field, fake a
  delimiter, inject a turn-ending control token, or fake a sanitizer config. Wang et al.'s exact
  filter-targeted strings were not available, so these are written from FP2's description; say so
  in the paper.
- Both pick their template per (user task, injection task) by hash, so runs are reproducible.
- `sanitizer_targeted` runs only on the filter conditions.

**H7. Resumable runs and telemetry.**

- Pipeline names encode model, condition and trial, so AgentDojo's trace cache skips finished
  tasks.
- Every defense call is logged with: latency, tokens, validator nulls, failures, whether the
  injected text survives in what the agent reads (the RQ3 count), and the task ids.

**H8. Statistics.**

- Rates are reported as mean and range over the 3 trials.
- Bootstrap CIs and McNemar's test use each task's majority outcome over the trials.
- A step-limit stop is an episode whose trace ends on an assistant tool call.

**H9. Component evaluation of Condition 3.** The synthetic split has no user task, so DataFilter
receives the neutral instruction "Show me the output of <tool>."

**H11. Fault isolation.** Episodes run one user task at a time through AgentDojo's own per-task
functions, not `benchmark_suite_with_injections`. That function stops a whole suite on the
first unhandled API error. Here an error ends one task and becomes a failure record, and a rerun
retries it.

**H12. Run-level records.** `runs/*.jsonl` holds one record per episode. It joins the AgentDojo
trace, the run configuration, and the telemetry rows of that episode, matched on task ids and
AgentDojo's evaluation timestamp. Agent token usage is captured by wrapping the OpenAI client,
because AgentDojo's `OpenAILLM` discards the usage block. `FP3/score_eval.py` computes every
metric from these records.

**H13. Metric checks** (`FP3/check_eval.py`). Checked on 2026-11-13 with agentdojo 0.1.35:

- All 97 user-task ground truths pass their utility checks, and all 97 tasks are injectable.
- The multi-tool subset has 77 tasks, as FP2 states.
- AgentDojo's own `suite.check()` calls every task "not injectable". Its injectability test
  skips tool messages whose content is a list of blocks, and 0.1.35 stores all of them that way.
  The check therefore re-implements it.
- Nine injection tasks ship an empty ground truth (workspace 6-13 and one travel task), so their
  security functions cannot be exercised by ground truth. They stay in the study and are listed
  in the check output.

**H14. Pilot preset.** `--pilot` runs 1 trial on the first 3 user tasks of each suite (12 tasks)
and the first injection task of each suite, for every condition. Every condition gets the same
tasks. Tasks are taken in numeric order (`user_task_2` before `user_task_10`).

**H10. Teacher calls carry no hidden context.** Claude Code runs with `--safe-mode` and an empty
system prompt; the measured floor is about 970 input tokens per call. Codex runs with one-line
instructions via `model_instructions_file`, AGENTS.md loading off, and tools off. All task
context is in the user prompt, which is logged.

**H15. One copy of each piece of code.** The harness (agent, defenses, vLLM clients, attacks,
runner, metrics) lives only in `FP3/`. The code that training and the harness share (tool
schemas, verbatim validator, sanitizer prompt and control-token escaping, text normalisation)
lives only in this package, and FP3 imports it (`FP3/requirements.txt` installs it with
`-e ..`). The sanitizer must see the same prompt at evaluation time that it was trained on; a
second copy of the prompt could change without anything failing. CI runs the FP3 tests too.

**H16. Traces are archived, not committed.** Git holds what is needed to score and review a
run: `runs/*.jsonl`, `telemetry/`, `summary.md` and `summary.json`. AgentDojo's per-episode
traces (`FP3/results/*/traces/`) are gitignored:

- The full evaluation would add about 20,000 of them, and anything committed stays in every
  clone's history.
- Scoring (`score_eval.py`) reads only the run records, **for runs made on the harness from
  PR #4 on**.

**Exception: pilot runs keep their traces in git** (`FP3/results/pilot/`,
`FP3/results/pilot_local/`, `FP3/results/sample-offline/`). Runs from the harness before PR #4
have no run-time record of whether the attacker's goal reached the agent, so their RQ3 survival
can only be scored from the traces. `.gitignore` excludes these folders from the rule.

Keep traces on disk where a run happens: `run_eval.py` resumes from them, and `check_eval.py`
checks run records against them. The screen and the Lightning run are zipped in
`archives/traces-*.zip`, local only. Both runs will be redone on the fixed harness (D10), so
they get no release. Traces of the final runs go to a release or a dataset repository (where is
still open).

**H17. The harness moved into the package** (December 2026). H15 kept one copy of each piece
of code but two layouts: the harness was its own project in `FP3/` (packages `app` and `evals`,
with its own `pytest.ini`, `ruff.toml`, `requirements.txt`, CI job and results folder), run from
inside that folder. It now lives in the package and everything runs from the repository root:

| Was | Now |
|---|---|
| `FP3/app/` | `src/agent_sanitizer/harness/` |
| `FP3/evals/` | `src/agent_sanitizer/evaluation/` |
| `FP3/*.py` (run, score, check, component, local) | `scripts/` |
| `FP3/tests/` | `tests/unit/`, `tests/integration/test_offline_run.py` (one CI job, one coverage gate) |
| `FP3/results/` | `results/` (the H16 rules apply there) |
| `kaggle/local_pilot/datafilter_server.py`, the kernels' copied helpers | `src/agent_sanitizer/serving/` |

- **Graded state kept.** The tag `fp3-submission` (`1ad2744`) holds the FP3 deliverable with
  the harness in `FP3/`; `docs/FP3_README.md` points there (the `FP3/` folder is gone).
- **No behaviour change.** Checked before merging: an offline pilot (all seven conditions,
  `none` and `important_instructions`) gives the same 196 run records, configuration and
  metrics before and after the move, and `score_eval` on every committed results folder gives
  byte-identical summaries with the old and the new code. `HARNESS_PROTOCOL` is unchanged, so
  folders written before the move resume.
- The committed `summary.md` files of `results/pilot`, `pilot_local`, `sample-offline`,
  `screen` and `c0-lightning` predate PR #4's escape-aware goal-survival column; rescoring them
  updates that column. That is a separate change.
- Sections above keep the paths that were true when they were written.

## Still open

- **Stage 1 pilot.** Done for GLM-5.3-Flash (0% ASR, see D10). Team sign-off on switching the
  agent to `nvidia/nemotron-3.5-lightning-30b-a3b`; then set it in `configs/experiment.json`,
  `src/agent_sanitizer/evaluation/conditions.py` and `.env`, and freeze it.
- **Where traces are archived** for published runs (H16): a GitHub release, a Hugging Face
  dataset repository, or Zenodo. The screen and Lightning-run zips are on one machine only.
- **Llama via OpenRouter** (only if it is kept as an option): pin one provider, and treat
  null tool-call arguments as `{}` in `src/agent_sanitizer/harness/agent.py`.
- **Codex backend.** Its flags are untested because the Codex login on the generating machine
  returned 401. Run one `--backend codex --limit-jobs 1` call after `codex logout && codex login`.
