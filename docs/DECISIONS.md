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

## Still open

- **Stage 1 pilot.** Confirm `z-ai/glm-5.3-flash` on NVIDIA's endpoint: tool calling, rate
  limits, and Condition 0 utility near published numbers. Then freeze it in `.env`.
- **Codex backend.** Its flags are untested because the Codex login on the generating machine
  returned 401. Run one `--backend codex --limit-jobs 1` call after `codex logout && codex login`.
