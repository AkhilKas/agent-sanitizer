# Kaggle: train the adapters and run the FP3 filter conditions

Kaggle's free **GPU T4 x2** (2 × 15 GB, compute capability 7.5, no native bf16) is enough for the
whole pipeline: QLoRA training of both adapters, and vLLM serving of Qwen3-4B + LoRA (Conditions
2, 2-S, 4, 4-T) and DataFilter-8B with tensor parallelism (Condition 3). Conditions 0 and 1 need
no GPU; run them locally with `scripts/run_eval.py`.

| Folder | Kernel | What it does | Time on T4 x2 |
|---|---|---|---|
| `vllm-smoke/` | `agent-sanitizer-vllm-smoke` | checks that vLLM serves both filter models on a T4 | ~20 min |
| `train/` | `agent-sanitizer-train-adapters` | trains c4 (JSON targets) on GPU 0 and c4t (text targets) on GPU 1, in parallel | ~15 min each (199 samples) |
| `eval/` | `agent-sanitizer-fp3-pilot` | serves the filters, runs `run_eval.py --pilot` for C2, C2-S, C3, C4, C4-T, plus `component_eval.py` | many hours (see below) |
| `eval-c3/` | `agent-sanitizer-c3-eval` | Condition 3 (DataFilter, fp16 over both T4s) under the reduced evaluation D11: 392 episodes, 16 agent processes | a few hours |

## Condition 3 under D11 (`eval-c3/`)

Runs unattended for up to 12 h, so nothing has to stay open on your computer. It needs no
adapters. Before reading the API key it starts DataFilter and filters 5 test samples, so a run
started from the CLI (which can't read secrets) checks the setup and stops with
`FILTER CHECK PASSED` / `STOPPED AFTER THE CHECK`.

```bash
kaggle/make_bundle.sh <your-kaggle-username>
kaggle datasets version -p build/kaggle-bundle -m "<message>" --dir-mode zip
kaggle kernels push -p kaggle/eval-c3 --accelerator NvidiaTeslaT4
```

Then on kaggle.com: open the notebook, **Edit**, **Add-ons → Secrets** → attach
`NVIDIA_API_KEY`, check **GPU T4 x2** and **Internet on**, and **Save Version → Save & Run All**.
Don't run Delta's C3 job at the same time: both use the same key's rate limit. Afterwards:
`kaggle kernels output <user>/agent-sanitizer-c3-eval -p <empty-dir>`.

## One-time setup

1. `uv tool install kaggle --with six` (the plain pip package can miss `six`), then put your API
   token in `~/.kaggle/` as the Kaggle docs describe.
2. Replace `akhilkas` with your Kaggle username in the three `kernel-metadata.json` files.
3. Build and upload the input bundle (code + `data/final/`):

   ```bash
   kaggle/make_bundle.sh <your-kaggle-username>
   kaggle datasets create -p build/kaggle-bundle     # later: kaggle datasets version -p ... -m "..."
   ```

## Train the adapters

```bash
kaggle kernels push -p kaggle/train
kaggle kernels status <user>/agent-sanitizer-train-adapters
kaggle kernels output <user>/agent-sanitizer-train-adapters -p <empty-dir>
```

Output: `c4/adapter`, `c4t/adapter` (each with `run_info.json`) and the training logs. Batch 1 ×
gradient accumulation 16 keeps the study's effective batch of 16; batch 4 runs out of memory on a
15 GB T4. The pilot adapters are attached to the GitHub release `pilot-adapters-v1`.

## Run the filter conditions

The eval kernel reads the adapters from the training kernel's output (`kernel_sources`) and needs
the agent's API key as a **Kaggle secret** named `NVIDIA_API_KEY`.

1. `kaggle kernels push -p kaggle/eval`. This run stops at once: runs started from the CLI cannot
   read secrets.
2. Open the notebook on kaggle.com, **Edit**. Under **Add-ons → Secrets**, attach
   `NVIDIA_API_KEY`. Check that the accelerator is **GPU T4 x2** and **Internet** is on.
3. **Save Version → Save & Run All (Commit)**, not Quick Save. Then you can close the browser.
4. When it finishes: `kaggle kernels output <user>/agent-sanitizer-fp3-pilot -p <empty-dir>`, copy
   `results/pilot/` next to the local C0/C1 results in `results/pilot/`, and run
   `python scripts/score_eval.py results/pilot` and `python scripts/check_eval.py --results results/pilot`
   from the repository root.

**Time.** The agent runs on NVIDIA's free tier, which was slow (30 s to several minutes per call)
and sometimes rate-limited. A run is capped at 12 h. To resume, upload the partial
`results/pilot/` as a dataset, add it to `dataset_sources`, and set `RUN_COMPONENTS = False` if
components are done: the script copies it in and `run_eval.py` skips every episode that has a
trace. Episodes that failed (429s, killed runs) are recorded as failures and retried.

**Gotchas we hit**
- A vLLM server started with `shell=True` survives `terminate()` and keeps its GPU memory; the
  scripts start servers in their own process group and kill the group.
- The FlashAttention-2 "not supported" message on T4 is harmless.
- Kaggle unpacks `code.tar.gz` to `code/` inside the dataset.
