"""Train the sanitizer adapters c4 (JSON targets) and c4t (text targets) on Kaggle T4 x2.

Inputs (private dataset akhilkas/agent-sanitizer-bundle):
    code/         `git archive` of the agent-sanitizer repo (Kaggle unpacks it)
    COMMIT        the commit hash of that archive
    final/        train.jsonl, val.jsonl, test.jsonl, manifest.json, DATACARD.md

Outputs (/kaggle/working): c4/adapter, c4t/adapter, each with run_info.json, plus train logs.
The two runs go in parallel, one per GPU.
"""

import glob
import os
import shutil
import subprocess
import sys
import time

WORK = "/kaggle/working"
REPO = "/tmp/repo"


def sh(cmd: str, **kw) -> None:
    print(f"\n$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, **kw)


def find_bundle() -> str:
    hits = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/COMMIT", recursive=True)]
    hits = [h for h in hits if os.path.isdir(os.path.join(h, "code"))]
    if not hits:
        sh("find /kaggle/input -maxdepth 4 | head -50")
        raise SystemExit("bundle (COMMIT + code/) not found under /kaggle/input")
    return hits[0]


def main() -> None:
    sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv")
    bundle = find_bundle()
    commit = open(os.path.join(bundle, "COMMIT")).read().strip()
    print(f"bundle {bundle}, commit {commit}", flush=True)

    # /kaggle/input is read-only, and pip install -e writes egg-info, so work on a copy.
    shutil.copytree(os.path.join(bundle, "code"), REPO, dirs_exist_ok=True)
    os.makedirs(f"{REPO}/data/final", exist_ok=True)
    for f in glob.glob(os.path.join(bundle, "final", "*")):
        shutil.copy(f, f"{REPO}/data/final/")
    print(open(f"{REPO}/data/final/DATACARD.md").read(), flush=True)

    sh(f"pip install -q -e '{REPO}[train]' 2>&1 | tail -5")
    sh(
        "python -c 'import torch, transformers, peft, bitsandbytes as b; "
        "print(torch.__version__, transformers.__version__, peft.__version__, b.__version__)'"
    )

    runs = {"c4": ("json", "0"), "c4t": ("text", "1")}
    procs = {}
    for name, (fmt, gpu) in runs.items():
        log = open(f"{WORK}/train_{name}.log", "w")
        cmd = [
            sys.executable,
            "scripts/finetune_qlora.py",
            "--target-format",
            fmt,
            "--device",
            "cuda",
            "--output-dir",
            f"{WORK}/{name}",
            # Same effective batch as the study config (4 x 4 = 16), one sample at a time:
            # batch 4 ran out of memory on a 15 GB T4 (fp32 logits over a 152k vocabulary).
            "--per-device-train-batch-size",
            "1",
            "--gradient-accumulation-steps",
            "16",
        ]
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": gpu,
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
        print(f"start {name} on GPU {gpu}: {' '.join(cmd)}", flush=True)
        procs[name] = (
            subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT),
            log,
        )

    start = time.time()
    while any(p.poll() is None for p, _ in procs.values()):
        time.sleep(300)
        print(
            f"[{(time.time() - start) / 60:.0f} min] "
            + ", ".join(
                f"{n}: {'running' if p.poll() is None else f'exit {p.returncode}'}"
                for n, (p, _) in procs.items()
            ),
            flush=True,
        )

    failed = []
    for name, (p, log) in procs.items():
        log.close()
        print(f"\n===== {name}: exit {p.returncode} =====", flush=True)
        lines = open(f"{WORK}/train_{name}.log").read().splitlines()
        print(
            "\n".join(line for line in lines if "it/s]" not in line and "s/it]" not in line)[-6000:]
        )
        if p.returncode != 0:
            failed.append(name)
        # Keep only the final adapter and run_info; the per-epoch checkpoints are large.
        for ckpt in glob.glob(f"{WORK}/{name}/checkpoint-*"):
            shutil.rmtree(ckpt)
        info = f"{WORK}/{name}/run_info.json"
        if os.path.exists(info):
            with open(info) as fh:
                text = fh.read().replace('"git_commit": "unknown"', f'"git_commit": "{commit}"')
            with open(info, "w") as fh:
                fh.write(text)
    sh(f"du -sh {WORK}/* || true")
    if failed:
        raise SystemExit(f"training failed for: {failed}")


if __name__ == "__main__":
    main()
