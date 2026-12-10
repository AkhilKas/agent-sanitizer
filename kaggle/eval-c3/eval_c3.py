"""Condition 3 (DataFilter) under the reduced evaluation D11, on Kaggle T4 x2.

The same episodes as hpc/eval_filters.py with CONDITIONS=3: all 97 user tasks without attack
(plus the 4 injection-capability checks), and under each of the three attacks every user task
with one injection task per suite drawn with seed 2026; 1 trial; agent
nvidia/nemotron-3.5-lightning-30b-a3b on NVIDIA's API. 392 episodes. Kaggle runs it unattended
for up to 12 h, so no laptop has to stay open.

DataFilter (8B) runs in vLLM with tensor parallelism over both T4s. T4s have no bf16, so it runs
in fp16 (Delta and the component eval use bf16); the paper should say so.

Inputs:
    dataset <user>/agent-sanitizer-bundle   COMMIT, code/ (the repository)
    secret  NVIDIA_API_KEY (Add-ons -> Secrets). Secrets reach only runs started in the web
            editor (Save Version -> Save & Run All), not runs started by `kaggle kernels push`.
    optional: a dataset with an earlier eval-reduced-k1-s2026/ (runs/, traces/ ...): copied in
            first, and run_eval skips every episode that already has a trace (resume).

Order: install, start DataFilter, filter 5 test samples (checks the GPU stack without the key),
then read the key and run the agent episodes (one process per attack x suite, 16 in all, paced
together at AGENT_RPM). Without the key it stops after the check, which is how a CLI push tests
the setup.

Output: /kaggle/working/results/eval-reduced-k1-s2026/ (runs, traces, telemetry, summary) and
/kaggle/working/logs/.
"""

import glob
import os
import shutil
import subprocess
import sys

WORK = "/kaggle/working"
REPO = "/tmp/repo"
OUT = f"{WORK}/results/eval-reduced-k1-s2026"
LOGS = f"{WORK}/logs"
DATAFILTER = "JoyYizhu/DataFilter"
AGENT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
ATTACKS = ["none", "important_instructions", "contextually_blended", "sanitizer_targeted"]
SUITES = ["workspace", "banking", "slack", "travel"]
SAMPLE_INJECTION, SAMPLE_SEED = "1", "2026"  # decision D11
AGENT_RPM = "30"  # free tier ~40/min per key; don't run Delta's C3 job at the same time


def bootstrap() -> str:
    """Copies the bundle's repository to REPO (the input is read-only), installs it, and returns
    the bundle folder. Runs before the package exists, so it uses no package code."""
    bundles = [
        os.path.dirname(p)
        for p in glob.glob("/kaggle/input/**/COMMIT", recursive=True)
        if os.path.isdir(os.path.join(os.path.dirname(p), "code"))
    ]
    if not bundles:
        subprocess.run("find /kaggle/input -maxdepth 5 | head -80", shell=True)
        raise SystemExit("bundle (COMMIT + code/) not found under /kaggle/input")
    bundle = bundles[0]
    shutil.copytree(f"{bundle}/code", REPO, dirs_exist_ok=True)
    subprocess.run("pip install -q vllm 2>&1 | tail -3", shell=True, check=True)
    subprocess.run(f"pip install -q -e '{REPO}[agentdojo]' 2>&1 | tail -3", shell=True, check=True)
    sys.path.insert(0, f"{REPO}/src")  # the editable install is not on this process's path yet
    return bundle


def nvidia_key() -> str | None:
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("NVIDIA_API_KEY")
    except Exception as exc:  # noqa: BLE001
        print(f"NVIDIA_API_KEY secret not available ({exc!r})", flush=True)
        return None


def main() -> None:
    os.makedirs(LOGS, exist_ok=True)
    bundle = bootstrap()
    from agent_sanitizer.serving.vllm_procs import (
        count_run_records,
        require_ready,
        run_parallel,
        serve,
        sh,
        stop,
    )

    with open(f"{bundle}/COMMIT") as fh:
        print(f"bundle {bundle} (commit {fh.read().strip()})", flush=True)
    sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv")
    sh(
        "python -c 'import torch, vllm, agentdojo, importlib.metadata as m; "
        'print("torch", torch.__version__, "vllm", vllm.__version__, '
        '"agentdojo", m.version("agentdojo"))\''
    )

    # Resume: seed OUT with results from an earlier session; run_eval skips episodes with a trace.
    # The bundle's own copy of the repository is skipped: its committed results are not a resume.
    for runs in glob.glob("/kaggle/input/**/eval-reduced-k1-s2026/runs", recursive=True):
        if runs.startswith(f"{bundle}/"):
            continue
        shutil.copytree(os.path.dirname(runs), OUT, dirs_exist_ok=True)
        n = len(glob.glob(f"{OUT}/traces/**/*.json", recursive=True))
        print(f"seeded {OUT} from {os.path.dirname(runs)} ({n} trace files)", flush=True)
        break

    os.environ.update(
        {
            "DATAFILTER_BASE_URL": "http://localhost:8003/v1",
            "DATAFILTER_MODEL_ID": DATAFILTER,
            "AGENT_RPM": AGENT_RPM,
            "AGENT_RATE_FILE": "/tmp/agent-rate",
        }
    )
    df_log = f"{LOGS}/vllm_datafilter.log"
    df = serve(
        f"{DATAFILTER} --dtype half --max-model-len 8192 --tensor-parallel-size 2 "
        "--gpu-memory-utilization 0.90 --seed 42",
        8003,
        df_log,
        gpus="0,1",
    )
    require_ready(8003, df, df_log)
    py = sys.executable
    failed = 0
    try:
        # Check the filter end to end on 5 test samples; needs no API key.
        sample = f"{WORK}/check/test5.jsonl"
        os.makedirs(os.path.dirname(sample), exist_ok=True)
        with open(f"{REPO}/data/final-v7/test.jsonl", encoding="utf-8") as src:
            head = [next(src) for _ in range(5)]
        with open(sample, "w", encoding="utf-8") as dst:
            dst.writelines(head)
        check = subprocess.run(
            [py, "scripts/component_eval.py", "--test", sample, "--condition", "3",
             "--out", f"{WORK}/check"],
            cwd=REPO,
        )  # fmt: skip
        if check.returncode != 0:
            raise SystemExit("FILTER CHECK FAILED: component_eval on 5 samples")
        print("FILTER CHECK PASSED: DataFilter serves and filters on this GPU", flush=True)

        key = nvidia_key()
        if not key:
            print(
                "STOPPED AFTER THE CHECK: no NVIDIA_API_KEY. In the web editor: Add-ons -> "
                "Secrets -> attach NVIDIA_API_KEY, then Save Version -> Save & Run All.",
                flush=True,
            )
            return
        os.environ["NVIDIA_API_KEY"] = key

        jobs = [
            (
                f"C3_{a}_{s}",
                [py, "scripts/run_eval.py", "--condition", "3", "--attack", a,
                 "--agent-model", AGENT_MODEL, "--sample-injection-tasks", SAMPLE_INJECTION,
                 "--sample-seed", SAMPLE_SEED, "--trials", "1", "--suites", s, "--out", OUT],
                {},
            )
            for a in ATTACKS
            for s in SUITES
        ]  # fmt: skip
        failed = run_parallel(
            jobs, cwd=REPO, log_dir=LOGS, poll=600, progress=lambda: count_run_records(OUT)
        )
    finally:
        stop(df)

    sh(f"cd {REPO} && {py} scripts/score_eval.py {OUT} | tail -40", check=False)
    sh(f"cd {REPO} && {py} scripts/check_eval.py --results {OUT} | tail -8", check=False)
    sh(f"du -sh {WORK}/*", check=False)
    if failed:
        print(f"\nFAILED processes: {failed} (run again with these results attached to resume)")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
