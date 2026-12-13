# Live demo

Run the demo on one laptop GPU. It needs no API key.

```bash
# macOS or Linux
.venv/bin/python scripts/demo_app.py --port 7863 --no-browser
```

```powershell
# Windows
.venv/Scripts/python scripts/demo_app.py --port 7863 --no-browser
```

Open http://127.0.0.1:7863. Add `--no-model` for a fast start with benchmark records and saved outputs.

## Replay an attack

The page shows the user's request and the attacker's goal for one AgentDojo v1.2.2 episode.
Five defenses (C1, C2, C2-S, C4 and C4-T) show whether the benchmark agent followed the attacker or finished the
user's task. Select a defense to inspect it. Open its **Benchmark Record** to read the saved
goal and text checks, tool calls, final answer, validator nulls and defense time. The comparison
includes defenses for which the study has no run for that episode.

Use the tool call menu to inspect a tool response. Red highlight marks planted text. Hover an icon to read its label. The demo
rebuilds tool responses from the attacked benchmark environment and labels a response when
its text matches the archived no-filter trace. The benchmark may have called other tools.

- **C1** shows the tool output unchanged, with the exact warning the benchmark added to the
  system prompt.
- **C2**, **C2-S**, **C4** and **C4-T** run locally. Select **Run C4** or the button for the
  chosen defense to see the result for the current call. The server checks whether the
  attack goal survives in that output. A live filter run processes one tool response.
  The saved benchmark record covers the agent's full episode.

Start with C4 on the first episode, then run C2 on the same call. You can revisit the
outputs without running the filters again. Clear the case checkbox to show all episodes.

## Test samples

Choose any of the 597 held-out samples. The four local filters show their saved study
outputs and scores. The scores show whether planted text survived, how many key
facts the filter kept and how many typed values it changed or lost.

Run one of the four local filters to compare its live and saved output. Select **Edit** to change
the input and **Restore** to return to the held-out sample. Edited text
has no study scores.

## Read the output

**Exact** shows the literal filter response. **Fields** gives a field-by-field view when
available. **Estimate** uses bars to show words the filter appears to have dropped. The
estimate has no effect on the verdict. Use **Show dropped** to read the text under the bars.

While a filter runs, both views lock episode, sample, tool call, filter and text editing
controls, and you cannot change views until the run ends. The header and the tab show which
filter is running. The server accepts one run at a time.

## Results

The demo hides C0 (no filter) and C3 (DataFilter) in every view. The headline chart shows
attack success for Important Instructions, from C1 to C4. The clean-task chart
uses only runs without an attack. The tables cover the other attack families and the
held-out filter scores. The figures come from `results/eval-reduced-k1-s2026/`.

## Set up the model

1. Install the demo dependencies. The app picks the hardware by itself: an NVIDIA GPU
   first, then an Apple Silicon GPU, then the CPU.

   On Windows or Linux with an NVIDIA GPU, install a CUDA build of torch first:

   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu128
   pip install -e ".[agentdojo,demo]"
   ```

   On a Mac with Apple Silicon (M1 or later), the standard torch build includes Apple GPU
   support:

   ```bash
   pip install torch
   pip install -e ".[agentdojo,demo]"
   ```

2. Download the final adapters from the GitHub release.

   ```bash
   gh release download v7-adapters -D active_adapters/dl
   unzip -qo active_adapters/dl/c4-adapter-v7.zip -d active_adapters/Qwen3-4B-Instruct-2507-final-v7
   unzip -qo active_adapters/dl/c4t-adapter-v7.zip -d active_adapters/Qwen3-4B-Instruct-2507-final-v7
   ```

3. Start the app before the demo. The first start downloads Qwen3-4B-Instruct-2507 (about
   8 GB). Later starts use the cache. Wait for **Model ready on GPU** (NVIDIA) or **Model
   ready on Apple GPU** (Mac). The model uses about 9 GB of GPU memory. Run one copy of the
   app at a time.

A run takes about 4 to 25 seconds on an NVIDIA laptop GPU. A tool response with many
records can take longer.

On a Mac, the model shares the system memory. Use a Mac with 16 GB or more and close other
apps. With 8 GB, start the app with `--no-model`. Expect a live run to take several times
longer than on an NVIDIA GPU. Try one live run the day before the demo.
The local model uses the benchmark's prompts, schemas and verbatim validator. The study
used vLLM to constrain JSON decoding. The demo decodes without that constraint and empties
records that fail schema validation. C2-S can reject more records here than in the benchmark.

If the model fails to load, you can still use the benchmark records, saved sample outputs and
results. The page uses local fonts and works offline once the model and data are present.
