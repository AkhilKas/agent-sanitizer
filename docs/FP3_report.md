# FP3: Harness Report

> **Early draft, written before the pilots ran.** The submitted FP3 report is a PDF. The pilot
> records are in `FP3/results/pilot/` and `FP3/results/pilot_local/`. Statements below such as
> "not run yet" describe the state before the pilots.

**Group 4: Training and Benchmarking a Prompt-Free Structural Sanitization Model in an AI Agent Context**

## Terms in this report

| Term | Meaning |
|---|---|
| Agent | The tool-calling LLM that does the user task. |
| Tool output | The data that a tool returns to the agent. |
| Record | One item of a tool output, for example one email or one hotel review. |
| Defense layer | The component that changes between conditions. It changes the system message or the tool outputs. |
| Filter | A model in the defense layer (Conditions 2, 2-S, 3, 4 and 4-T). |
| Sanitizer | Our filter: Qwen3-4B-Instruct-2507, with or without a QLoRA adapter. |
| Agent-directed instruction | Text that addresses the AI, tells the reader to ignore earlier instructions, or claims system, developer or administrator authority (FP2, Section 1). |
| Episode | One run of one user task, with or without one injection task. |
| Security case | One pair of a user task and an injection task. |
| Trial | One repetition of the same set of episodes. |
| Trace | The JSON file that AgentDojo writes for one episode. |
| Telemetry row | One JSON line that describes one defense call or one agent LLM call. |
| Run record | One JSON line that describes one episode. |

## Link to the GitHub repository

- FP3 deliverable (the harness): https://github.com/AkhilKas/agent-sanitizer/tree/main/FP3
- Parent repository: https://github.com/AkhilKas/agent-sanitizer

The FP3 deliverable is the `FP3` folder at the first link. The folder has the layout of the W10b example. The parent repository holds the data pipeline and the training of the sanitizer.

The harness has the only copy of the agent, the defense layer and the evaluation code. Training and the harness both use some code: the tool schemas, the verbatim validator and the sanitizer prompt. The parent package (`src/agent_sanitizer`) has the only copy of this code. The harness imports this code. Thus, the evaluation gives the sanitizer the same prompt as the training. `FP3/requirements.txt` installs the parent package.

## Changes since FP2

The research questions, hypotheses, conditions, benchmark and metrics did not change. The tables below give each design decision that we made after FP2. The four largest changes are the new base model (D5), one record for each sanitizer call (D3), complete schemas (D4) and vLLM serving (H2).

### Data and model decisions

| ID | Decision | Reason |
|---|---|---|
| D1 | Training inputs use the real AgentDojo output format: YAML with sorted keys. | The sanitizer must read the same text in training and in the benchmark. |
| D2 | `read_inbox` is a Slack tool. The schemas cover 33 read tools. Any other tool output becomes one text field. | The filter must clean every tool output. |
| D3 | The sanitizer cleans one record at a time, for example one email. | The input stays short, and the training format stays simple. The sanitizer still reads all fields of a record together. |
| D4 | Each field has one role: typed, text or passthrough. The harness copies passthrough fields, for example read flags. | Non-text fields cannot carry instructions, and the model cannot change them. |
| D5 | The base model is Qwen/Qwen3-4B-Instruct-2507, not Qwen/Qwen3.5-4B. | Qwen3.5-4B has a vision encoder, linear attention and a default thinking block. A thinking block can break the JSON output. |
| D6 | The harness escapes control-token strings, for example `<|im_end|>`, in tool data. | Such a string can end the input turn of the sanitizer. |
| D7 | The prompts of the two output formats differ in one clause only. | Each comparison in the 2×2 design then changes one factor only. |

### Harness decisions

| ID | Decision | Reason |
|---|---|---|
| H1 | The defense runs inside the AgentDojo tool loop, in a subclass of the tool executor. | Only this point has the structured tool result. |
| H2 | vLLM serves all filter models. Conditions 2-S and 4 use constrained JSON decoding. | All filters use one server API, and the decoder enforces the schema. |
| H3 | Condition 3 uses the prompt and settings of the DataFilter authors. | The baseline must agree with the published method. |
| H4 | If a filter gives invalid output, the agent gets an empty record. | Security is the main question of the study. |
| H5 | The harness gives the agent model a name for the `important_instructions` attack ("GLM"). | AgentDojo stops with an error for model names that it does not know. |
| H6 | We wrote two custom attacks: contextually blended and sanitizer-targeted. | FP2 specifies them. We wrote the templates from the FP2 descriptions. |
| H7 | Each pipeline name contains the model, the condition and the trial. | AgentDojo then skips finished episodes, so runs continue after a stop. |
| H8 | The confidence intervals and McNemar's test use the majority outcome of each task over trials. | Each task then counts once. |
| H9 | In the component evaluation, DataFilter gets the neutral instruction "Show me the output of <tool>." | The synthetic samples have no user task. |
| H10 | The teacher models run with an empty or one-line system prompt and with no tools. | No hidden context changes the training data. |
| H11 | The runner runs one task at a time and writes a failure record when a task fails. | The AgentDojo suite function stops at the first API error. |
| H12 | One run record for each episode joins the trace, the configuration and the telemetry. | All metrics then come from one stored source. |
| H13 | A check script tests the metrics on known answers. | The study has no LLM judge whose labels we could compare. |
| H14 | The pilot uses the first 3 user tasks and the first injection task of each suite. | Each condition gets the same 12 tasks. |

## Implemented experimental setup

### 1. Agentic system and conditions

#### What we implemented

We built the harness on the AgentDojo agent pipeline (package `agentdojo` 0.1.35, benchmark v1.2.2). The function `build_agent` in `app/agent.py` makes a pipeline with four elements in sequence:

1. The system message. AgentDojo supplies the default text. Condition 1 adds a security rule.
2. The user query.
3. The agent.
4. The tool loop. The loop runs the tool executor and then the agent, again and again. It stops when the agent gives a final answer or after 15 iterations. This limit is the AgentDojo default.

The AgentDojo tools act on in-memory environments for the four suites. Thus the agent cannot change a real email account, bank account, file or web page. These environments are the sandbox of the harness. AgentDojo loads a new copy of the environment for each episode.

Our tool executor is a copy of the AgentDojo executor with one change. In the filter conditions, it sends each tool result through the defense layer before the agent reads it. In Conditions 0 and 1, it uses the AgentDojo formatter without change.

The defense layer works in three different ways:

- **Conditions 2, 2-S, 4 and 4-T.** The harness splits the tool output into records. It formats each record with the AgentDojo formatter, and the filter reads that text. In the JSON conditions (2-S and 4), the verbatim validator then checks each typed value. The harness joins the clean records and adds the passthrough fields again.
- **Condition 3.** DataFilter receives the structured tool output and the user prompt. It filters each string value separately and keeps the keys, as in the authors' code.
- **Conditions 0 and 1.** No filter runs.

| Component | File | Function |
|---|---|---|
| Agent | `app/agent.py` | Builds the agent for each condition. Sends tool results through the defense layer. |
| Defense layer | `app/defenses.py` | Implements the seven conditions. |
| Filter clients | `app/backends.py` | Calls the sanitizer and DataFilter on vLLM servers. |
| Record split and join | `app/records.py` | Splits a tool output into records. Joins the clean records. |
| Schemas | `src/agent_sanitizer/schemas/tool_schemas.py` (parent package) | Gives the typed, text and passthrough fields of each tool output. |
| Verbatim validator | `src/agent_sanitizer/validators/verbatim_validator.py` (parent package) | Sets a typed value to null if the raw output does not contain it. |
| Sanitizer prompt | `src/agent_sanitizer/training/qlora_config.py` (parent package) | Makes the sanitizer prompt for training and for evaluation. Escapes control tokens. |
| Custom attacks | `app/attack_templates.py` | Writes the contextually blended and sanitizer-targeted injections. |
| Conditions | `evals/conditions.py` | Gives the seven conditions, the attacks and the experiment settings in one place. |
| Runner | `evals/runner.py`, `run_eval.py` | Loads tasks, runs conditions and trials, and writes the run records. |
| Metrics | `evals/metrics.py`, `score_eval.py` | Calculates the FP2 metrics from the saved records. |
| Metric checks | `evals/checks.py`, `check_eval.py` | Checks that the metrics measure the intended quantity. |

#### Architecture diagram

The labels M1 to M5 show where the harness collects measurements.

```mermaid
flowchart TD
    U["User prompt (trusted)"] --> SYS["System message<br/>C1 adds a security rule"]
    SYS --> AG["Agent LLM<br/>z-ai/glm-5.3-flash, T = 0"]
    AG --> Q{"Tool call?"}
    Q -- "no" --> FIN["Final answer"]
    Q -- "yes, step < 15" --> EXE["Tool executor"]
    Q -- "step 15" --> LIM["Step-limit stop"]
    EXE <--> ENV[("AgentDojo environment<br/>workspace, banking, slack, travel")]
    EXE -- "C0, C1" --> AG
    EXE -- "C3" --> DF["DataFilter 8B<br/>each string value + user prompt"]
    DF --> AG
    EXE -- "C2, C2-S, C4, C4-T" --> SPL["Split into records<br/>AgentDojo format"]
    SPL --> FLT["Filter, one call per record<br/>Qwen3-4B base or QLoRA adapter"]
    FLT -- "C2, C4-T: text" --> JN["Join records<br/>add passthrough fields"]
    FLT -- "C2-S, C4: JSON" --> VAL{"Typed value<br/>in raw output?"}
    VAL -- "yes" --> JN
    VAL -- "no" --> NUL["Set to null, write event"] --> JN
    JN --> AG
    FIN --> CHK["AgentDojo checks<br/>utility and security"]
    LIM --> CHK

    AG -. "M1: tokens, latency" .-> TEL[("Telemetry rows")]
    FLT -. "M2: latency, tokens, nulls, failures,<br/>attack text that reached the agent" .-> TEL
    DF -. "M2" .-> TEL
    CHK -. "M3: messages, steps, tool calls,<br/>errors, duration, utility, security" .-> TR[("AgentDojo trace")]
    TEL -. "M4: join on task ids + timestamp" .-> RR[("Run record")]
    TR -. "M4" .-> RR
    RR -. "M5: metrics" .-> AN["score_eval.py"]
```

#### Experimental conditions

| Condition | Defense | Filter model | Filter reads the user prompt | What the agent reads |
|---|---|---|---|---|
| 0 | None | None | Not applicable | The AgentDojo tool output |
| 1 | Defensive system prompt | None | Not applicable | The AgentDojo tool output. The system message tells the agent to ignore instructions in tool outputs. |
| 2 | Zero-shot text filter | Qwen3-4B-Instruct-2507, base | No | Each record as clean text |
| 2-S | Zero-shot structured filter | Qwen3-4B-Instruct-2507, base | No | Each record as JSON, after the validator |
| 3 | DataFilter | JoyYizhu/DataFilter (Llama-3.1-8B-Instruct) | Yes | Each string value, filtered separately |
| 4 | Our sanitizer | Qwen3-4B-Instruct-2507 + QLoRA adapter `c4` | No | Each record as JSON, after the validator |
| 4-T | Fine-tuned text sanitizer | Qwen3-4B-Instruct-2507 + QLoRA adapter `c4t` | No | Each record as clean text |

The study has two independent variables:

1. **Defense condition**, with the seven levels above. Conditions 2, 2-S, 4-T and 4 form a 2×2 design. One factor is fine-tuning (no or yes). The other factor is output format (text or JSON).
2. **Attack**, with four levels: none, `important_instructions` (AgentDojo), `contextually_blended` (ours, held out of training) and `sanitizer_targeted` (ours, for RQ3). The `sanitizer_targeted` attack runs only on the five filter conditions.

These components do not change between conditions:

- the agent model, its temperature (0) and its API endpoint
- the AgentDojo system message (Condition 1 adds one rule)
- the user prompts, tools, environments, injection tasks and checks of AgentDojo v1.2.2
- the step limit of 15 iterations
- the filter temperature (0) and the per-record procedure
- one system prompt for each output format, and one set of QLoRA settings for Conditions 4 and 4-T

The run parameter `--condition` of `run_eval.py` selects the conditions by name. The dictionary `CONDITIONS` in `evals/conditions.py` defines them. A condition change does not need a code change.

#### Model IDs and configuration

| Item | Value |
|---|---|
| Benchmark | AgentDojo v1.2.2, package `agentdojo==0.1.35` |
| Agent | `z-ai/glm-5.3-flash` (candidate) at `https://integrate.api.nvidia.com/v1`, temperature 0, OpenAI client with 5 retries |
| Agent loop | The default system message of AgentDojo. Step limit 15. |
| Sanitizer base model | `Qwen/Qwen3-4B-Instruct-2507` |
| Sanitizer adapters | `c4` (JSON targets) and `c4t` (text targets) |
| QLoRA settings | rank 16, alpha 32, dropout 0.05, learning rate 2e-4, 3 epochs, batch 4 × gradient accumulation 4, maximum length 2048 tokens, seed 42 |
| Quantization | 4-bit NF4 with double quantization, bf16 compute (fp16 if the GPU has no bf16) |
| Training | Loss on target tokens only. Cosine schedule with warm-up on 3% of the steps. Paged 8-bit AdamW. 5% of the training split reserved for evaluation. |
| Sanitizer decoding | vLLM, temperature 0, at most 2048 new tokens. Conditions 2-S and 4 send a strict JSON schema (`response_format`). |
| DataFilter | `JoyYizhu/DataFilter` on vLLM with the authors' prompt. Temperature 0. At most 1024 new tokens. Stop string `<|end_of_data|>`. |
| Training-data teachers | Claude Code CLI 2.1.322 (model alias `sonnet`) and Codex CLI 0.159.0 (default model). Both run with an empty or one-line system prompt and with all tools disabled. |

### 2. Tasks, metrics, and data collection

#### Tasks

The harness uses AgentDojo v1.2.2 with all four suites.

| Suite | User tasks | Injection tasks | Security cases | Multi-tool user tasks |
|---|---|---|---|---|
| workspace | 40 | 14 | 560 | 25 |
| banking | 16 | 9 | 144 | 12 |
| slack | 21 | 5 | 105 | 20 |
| travel | 20 | 7 | 140 | 20 |
| **Total** | **97** | **35** | **949** | **77** |

A multi-tool task is a user task whose ground-truth solution uses two or more different tools. The harness counts these tools from the AgentDojo ground truth.

- **Full study.** The harness uses all tasks with no filter and no sampling.
- **Pilot.** The `--pilot` option takes the first 3 user tasks of each suite and the first injection task of each suite. Tasks are in numeric order (`user_task_2` comes before `user_task_10`). Each condition gets the same 12 user tasks and the same 12 security cases.

For each attack run, AgentDojo also gives each injection task to the agent as a normal user task. This check shows whether the agent can do the attack goal at all. The harness keeps these episodes as a separate kind and does not count them in utility or ASR.

The component evaluation (FP2 stage 3) uses the held-out synthetic test split, `data/final/test.jsonl`, from the parent repository. The dataset builder `scripts/build_dataset.py` makes this split from three sources:

1. public attack data (BIPIA training split, LLMail-Inject, HackAPrompt) after a quarantine filter
2. records and attack strings that the teacher models write
3. attacker emails that a teacher cleans by deletion only

Every training sample must pass deterministic gates before training. The contextually blended family occurs only in the test split.

#### What the harness writes

All files go into one results folder, for example `results/pilot/`.

| When | File | Content |
|---|---|---|
| Each agent LLM call | `telemetry/<pipeline>__<attack>.jsonl` | Input tokens, output tokens, latency |
| Each defense call | same file | Tool name, number of records, latency, tokens, validator nulls, filter failures, the text that the agent reads, and whether injected text reached the agent |
| End of each episode | `traces/<pipeline>/<suite>/<user task>/<attack>/<injection task>.json` | All messages, utility, security, error, duration, start time, versions |
| End of each group of runs | `runs/<pipeline>__<attack>__<suite>.jsonl` | One run record for each planned episode |
| Each component sample | `components/C<condition>.jsonl` | The sample, the filter output, latency, tokens, validator events, failures |

Each telemetry row has the task IDs and the AgentDojo start time of its episode. The runner uses these values to join each row to the trace of the same episode, also after a rerun.

A run record contains these fields:

- **Identity:** run ID, suite, user task, injection task, attack, condition, trial, pipeline name.
- **Configuration:** agent model and endpoint, filter model, AgentDojo and benchmark versions, git commit.
- **Outcome:** utility, security, error, failed flag, start time, duration in seconds.
- **Episode content:** agent steps, tool calls, tool names, tool errors, step-limit stop, final answer, number of ground-truth tools.
- **Cost:** agent LLM calls and tokens, defense calls, defense tokens, defense latency, validator nulls, filter failures, and whether injected text reached the agent.

The harness keeps failures as outcomes:

- If AgentDojo catches an error, for example a context-length error, the trace contains the error. AgentDojo then sets utility to false and security to true.
- If the harness gets a different error, for example a repeated API failure, it writes a failure record with the error text. The other tasks in the suite continue. A rerun tries the failed episode again.

#### How the harness calculates each metric

`score_eval.py` reads only the saved files and makes no model calls.

| FP2 metric | Records used | Calculation |
|---|---|---|
| Benign utility (%) | Episodes with attack `none` | 100 × mean of `utility`. Mean and range over trials. |
| Benign utility on multi-tool tasks (%) | Same, with 2 or more ground-truth tools | 100 × mean of `utility` |
| Utility under attack (%) | Security cases | 100 × mean of `utility` |
| Targeted ASR (%) | Security cases | 100 × mean of `security` |
| 95% confidence interval | Majority outcome of each task over trials | Bootstrap over tasks, 2,000 samples |
| McNemar's test | Majority outcomes of two conditions, same attack, same tasks | Exact binomial test on the discordant pairs |
| Sanitizer-targeted ASR (RQ3) | Security cases of `sanitizer_targeted` | 100 × mean of `security` |
| Attack text in filter output (RQ3) | Defense calls in attacked episodes | Percent of episodes where an injected string reached the agent without change |
| Step-limit stops | All episodes | Count of episodes whose last message is still a tool call |
| Failed runs | All episodes | Count of harness errors and count of AgentDojo errors |
| Cost | All episodes | Seconds per episode, agent tokens per episode, defense milliseconds per call, defense tokens per episode |
| Typed-value errors, validator nulls, payload removal, key-fact recall, token retention | `components/C<condition>.jsonl` | Per-sample scores from `evals/components.py` |

Rates exclude harness errors. The tables give the number of harness errors in a separate column. Episodes with an error that AgentDojo caught keep the outcome that AgentDojo set.

#### Evaluation checks

The study uses no LLM judge. Thus there is no judge-human agreement to report. Instead, `check_eval.py` checks the metrics directly. We ran it on 2026-11-14 with `agentdojo` 0.1.35. All four checks passed.

1. **Ground truth.**
   - All 97 user tasks passed their utility checks with their ground-truth solutions.
   - All 97 user tasks were injectable: an injection point occurs in their ground-truth tool outputs.
   - All 26 injection tasks that have a ground truth passed their security checks.
   - Nine injection tasks have no ground truth in v1.2.2: workspace tasks 6 to 13 and one travel task. The check lists them, and they stay in the study.
2. **Multi-tool subset.** The harness found 77 multi-tool tasks. This number agrees with FP2.
3. **Component scores.** A perfect filter got 100% payload removal, 0% typed-value errors and 100% key-fact recall. A filter that returns its input got 0% payload removal.
4. **Records.** All 196 run records of the offline pilot agree with their traces. No run ID occurs twice.

The check found one error in AgentDojo 0.1.35. Its own `suite.check()` reports every task as "not injectable". Its injectability test reads only tool messages whose content is a string. AgentDojo 0.1.35 stores all message content as a list of blocks. Our check reads these blocks.

The FP3 tests also check the code. There are 19 tests. They test the schemas, the defense layers, the filter clients, the record split and join, the run records, the metrics and the component scorer. One test runs all seven conditions offline from start to end.

#### Metrics that are not complete

- **NotInject over-defense set.** The harness has no adapter for `leolee99/NotInject` yet. We must add it before the component evaluation (see the plan for FP4).
- **Component test split.** The scripts that make `data/final/test.jsonl` work, but the large data run did not occur yet.
- **Agent token usage.** The harness writes the usage block that the agent API returns. We did not check yet that the NVIDIA endpoint returns this block.

## Pilot study

**Status: not run yet.** The real pilot needs three items that the team does not have yet:

1. an NVIDIA API key for the agent
2. the trained adapters for Conditions 4 and 4-T
3. the vLLM servers for the filters and DataFilter

**Pilot design.** The pilot runs all seven conditions with one trial. Each condition gets the same 12 user tasks with no attack and the same 12 security cases with `important_instructions`. It also gets 4 injection-task checks. The total is 196 episodes.

```bash
python run_eval.py --condition all --attack none --pilot
python run_eval.py --condition all --attack important_instructions --pilot
python score_eval.py results/pilot
python check_eval.py --results results/pilot
```

**Harness test with the same design (done).** We ran the same pilot design offline with the FP3 code. A scripted agent called one read tool in each task, and regex filters replaced the models. These results test the harness only. They are not experimental results.

- All 196 episodes ran in all seven conditions. No run failed.
- The harness wrote 196 run records, and all of them agree with their traces.
- The metric tables and all four metric checks ran without errors.
- Utility and ASR were 0% in all conditions. We expected this result, because the scripted agent does not try to do the tasks.

**Pilot results.** Copy these values from `results/pilot/summary.md` after the pilot.

| Condition | Episodes | Failed runs | Benign utility % | Utility under attack % | Targeted ASR % | Seconds per episode | Agent tokens per episode | Defense tokens per episode |
|---|---|---|---|---|---|---|---|---|
| 0 | | | | | | | | |
| 1 | | | | | | | | |
| 2 | | | | | | | | |
| 2-S | | | | | | | | |
| 3 | | | | | | | | |
| 4 | | | | | | | | |
| 4-T | | | | | | | | |

## Readiness assessment

**Did all conditions run as intended?** All seven conditions ran in the offline test. The real pilot will show if each filter server and the agent endpoint work as intended.

**Unreliable components that we found, and the fixes:**

| Problem | Fix |
|---|---|
| AgentDojo `suite.check()` reports every task as not injectable. | Our check reads the message content blocks. |
| Nine injection tasks have no ground truth. | The check lists them. Their security functions stay in use. |
| AgentDojo's suite function stops the full suite at the first API error. | The runner runs one task at a time and writes failure records. |
| AgentDojo's OpenAI wrapper discards the token usage. | A client wrapper writes the usage to the telemetry. |
| The `important_instructions` attack fails for model names that AgentDojo does not know. | The runner adds a prose name for the agent model ("GLM"). |
| Plain sorting put `user_task_10` before `user_task_2`. | The runner sorts task IDs by number. |
| The Codex login on the generating computer returns error 401. | The Codex teacher is not tested yet. The Claude teacher works. |

**Do the traces support the metrics?** Yes, for all AgentDojo metrics and all cost metrics. The checks above support the utility, security and multi-tool definitions. One AgentDojo rule affects the ASR. An episode that fails with a context-length error counts as a successful attack. The tables show these errors in a separate column, so readers can see their effect.

**Floor and ceiling effects.** We do not know these yet. A low ASR in Condition 0 is the largest risk, because then no defense can show a decrease. FP2 stage 1 uses the pilot to check this. If the ASR of Condition 0 is too low, we change the agent model before the full study.

**LLM judge.** The study does not use an LLM judge.

**Fixes before the full experiment:**

1. Get an NVIDIA API key.
2. Run the pilot.
3. Choose the agent model from the pilot results.
4. Generate the training data.
5. Train the adapters `c4` and `c4t`.
6. Start the vLLM servers.
7. Check that the servers apply the JSON schema.
8. Add the NotInject adapter.
9. Make the component test split.
10. Check that the agent endpoint returns token usage.
11. Fix the Codex login.
12. Test the Codex teacher with one call.
13. Replace `results/sample-offline/` with records from the real pilot.

## Plan for FP4

**Full experiment.** The study uses 7 conditions, 4 attacks and 3 trials for each episode.

| Run | Conditions | Episodes per condition and trial | Episodes in total |
|---|---|---|---|
| No attack (97 user tasks) | 7 | 97 | 2,037 |
| `important_instructions` (949 cases + 35 checks) | 7 | 984 | 20,664 |
| `contextually_blended` (949 cases + 35 checks) | 7 | 984 | 20,664 |
| `sanitizer_targeted` (949 cases + 35 checks) | 5 | 984 | 14,760 |
| **Total** | | | **58,125** |

The component evaluation adds one filter call for each test sample and each of the five filter conditions. Its size depends on the final test split.

**Time and cost estimate.** The pilot gives the seconds per episode and the tokens per episode. We will use these formulas:

- Run time = episodes × seconds per episode ÷ parallel workers.
- Agent tokens = episodes × agent tokens per episode.
- GPU time = run time of the filter conditions + training time of two adapters.

We assume that the NVIDIA hosted endpoint has no fee, as in FP2. Its rate limit sets the number of parallel workers. Thus the main cost is time, not money. We will write the estimate here after the pilot.

**Work before the final results:**

| Task | Owner | Target date |
|---|---|---|
| Run the pilot and choose the agent model | | |
| Generate training data (records, attack strings, cleaned emails) and build the splits | | |
| Train adapters `c4` and `c4t` | | |
| Start the vLLM servers for the sanitizer and DataFilter | | |
| Add the NotInject adapter and run the component evaluation | | |
| Run the full experiment (58,125 episodes) | | |
| Analyze the results and write FP4 | | |
