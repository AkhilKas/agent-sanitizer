# Design decisions after FP2

These are decisions taken while building the data pipeline and the training setup. Each one says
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

## Still open

- **Codex backend.** Its flags are untested because the Codex login on the generating machine
  returned 401. Run one `--backend codex --limit-jobs 1` call after `codex logout && codex login`.
