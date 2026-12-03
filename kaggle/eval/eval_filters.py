"""FP3 pilot for the five filter conditions (2, 2-S, 3, 4, 4-T) on Kaggle T4 x2.

Conditions 0 and 1 need no filter server and run elsewhere; their records are merged later.

Inputs:
    dataset <user>/agent-sanitizer-bundle   COMMIT, code/ (the repo), final/ (test.jsonl)
    kernel  <user>/agent-sanitizer-train-adapters   c4/adapter, c4t/adapter
    secret  NVIDIA_API_KEY (Add-ons -> Secrets; must be attached to this notebook). Secrets are
            only available to runs started in the web editor (Save Version -> Save & Run All),
            not to runs started by `kaggle kernels push`.
    optional: a dataset holding an earlier results/pilot/ (runs/, traces/ ...). It is copied in
            first and run_eval skips every episode that already has a trace (resume).

Phase A: one Qwen3-4B-Instruct-2507 vLLM server per T4, both with the c4 and c4t adapters.
         Conditions 2 and 2-S use GPU 0, Conditions 4 and 4-T use GPU 1. The NEW_ATTACKS run
         first (4 conditions x 2 attacks = 8 processes), then OLD_ATTACKS, then the component
         evaluation (RUN_COMPONENTS).
Phase B: DataFilter (8B) with tensor parallelism over both T4s for Condition 3, one process per
         attack x suite.

Outputs: /kaggle/working/results/pilot/ (runs, traces, telemetry, components) and server logs.
Kaggle caps a run at 12 h; with the free NVIDIA tier a full pilot can exceed that, so resume.

The process helpers come from agent_sanitizer.serving.vllm_procs, imported once the repository
is installed. Only the bootstrap (find the bundle, copy it, install it) is inline.
"""

import glob
import os
import shutil
import subprocess
import sys

WORK = "/kaggle/working"
REPO = "/tmp/repo"
OUT = f"{WORK}/results/pilot"
LOGS = f"{WORK}/logs"
QWEN = "Qwen/Qwen3-4B-Instruct-2507"
DATAFILTER = "JoyYizhu/DataFilter"
NEW_ATTACKS = ["contextually_blended", "sanitizer_targeted"]
OLD_ATTACKS = ["none", "important_instructions"]  # resumed: only failed episodes rerun
RUN_COMPONENTS = True  # set False when resuming from results that already have components/
SUITES = ["workspace", "banking", "slack", "travel"]
TEST_SET = "data/final/test.jsonl"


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
    os.makedirs(f"{REPO}/data/final", exist_ok=True)
    for f in glob.glob(f"{bundle}/final/*"):
        shutil.copy(f, f"{REPO}/data/final/")
    subprocess.run("pip install -q vllm 2>&1 | tail -3", shell=True, check=True)
    subprocess.run(f"pip install -q -e '{REPO}[agentdojo]' 2>&1 | tail -3", shell=True, check=True)
    sys.path.insert(0, f"{REPO}/src")  # the editable install is not on this process's path yet
    return bundle


def main() -> None:
    os.makedirs(LOGS, exist_ok=True)
    try:
        from kaggle_secrets import UserSecretsClient

        os.environ["NVIDIA_API_KEY"] = UserSecretsClient().get_secret("NVIDIA_API_KEY")
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f"NVIDIA_API_KEY secret not available ({exc!r}). In the notebook editor: "
            "Add-ons -> Secrets -> attach NVIDIA_API_KEY, then run again."
        ) from exc

    bundle = bootstrap()
    from agent_sanitizer.serving.vllm_procs import (
        count_run_records,
        find_input_dir,
        require_ready,
        run_parallel,
        serve,
        sh,
        stop,
    )

    sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv")
    adapters = find_input_dir("c4", "adapter/adapter_config.json").rsplit("/", 1)[0]
    with open(f"{bundle}/COMMIT") as fh:
        print(f"bundle {bundle} (commit {fh.read().strip()}), adapters {adapters}", flush=True)

    # Resume: seed OUT with results from an earlier session; run_eval skips episodes with a trace.
    for runs in glob.glob("/kaggle/input/**/pilot/runs", recursive=True):
        shutil.copytree(os.path.dirname(runs), OUT, dirs_exist_ok=True)
        n = len(glob.glob(f"{OUT}/traces/**/*.json", recursive=True))
        print(f"seeded {OUT} from {os.path.dirname(runs)} ({n} trace files)", flush=True)
        break

    sh(
        "python -c 'import vllm, agentdojo, importlib.metadata as m; "
        'print("vllm", vllm.__version__, "agentdojo", m.version("agentdojo"))\''
    )
    os.environ.update(
        {
            "SANITIZER_BASE_MODEL": QWEN,
            "SANITIZER_C4_MODEL": "c4",
            "SANITIZER_C4T_MODEL": "c4t",
            "DATAFILTER_BASE_URL": "http://localhost:8003/v1",
            "DATAFILTER_MODEL_ID": DATAFILTER,
        }
    )
    py = sys.executable

    def parallel(jobs):
        return run_parallel(jobs, cwd=REPO, log_dir=LOGS, progress=lambda: count_run_records(OUT))

    def run_eval(condition, attack, *extra):
        return [py, "scripts/run_eval.py", "--condition", condition, "--attack", attack,
                "--pilot", *extra, "--out", OUT]  # fmt: skip

    def component_eval(condition):
        return [py, "scripts/component_eval.py", "--test", TEST_SET, "--condition", condition,
                "--out", OUT]  # fmt: skip

    # ---------------- Phase A: Qwen + adapters, one server per GPU ----------------
    lora = (
        f"--enable-lora --max-lora-rank 16 "
        f"--lora-modules c4={adapters}/c4/adapter c4t={adapters}/c4t/adapter"
    )
    qwen_args = f"{QWEN} --dtype half --max-model-len 8192 --gpu-memory-utilization 0.90 {lora}"
    s0 = serve(qwen_args, 8000, f"{LOGS}/vllm_qwen_gpu0.log", gpus="0")
    s1 = serve(qwen_args, 8001, f"{LOGS}/vllm_qwen_gpu1.log", gpus="1")
    require_ready(8000, s0, f"{LOGS}/vllm_qwen_gpu0.log")
    require_ready(8001, s1, f"{LOGS}/vllm_qwen_gpu1.log")

    gpu_for = {"2": 8000, "2-S": 8000, "4": 8001, "4-T": 8001}

    def phase_a(attacks):
        return [
            (f"C{c}_{a}", run_eval(c, a), {"SANITIZER_BASE_URL": f"http://localhost:{port}/v1"})
            for c, port in gpu_for.items()
            for a in attacks
        ]

    # New attacks first (8 processes), then retry the episodes that failed earlier (resume).
    failed = parallel(phase_a(NEW_ATTACKS))
    failed += parallel(phase_a(OLD_ATTACKS))
    if RUN_COMPONENTS:
        failed += parallel(
            [
                (
                    f"components_C{c}",
                    component_eval(c),
                    {"SANITIZER_BASE_URL": f"http://localhost:{port}/v1"},
                )
                for c, port in gpu_for.items()
            ]
        )
    stop(s0, s1)

    # ---------------- Phase B: DataFilter over both GPUs ----------------
    df_log = f"{LOGS}/vllm_datafilter.log"
    df = serve(
        f"{DATAFILTER} --dtype half --max-model-len 8192 --tensor-parallel-size 2 "
        "--gpu-memory-utilization 0.90",
        8003,
        df_log,
        gpus="0,1",
    )
    require_ready(8003, df, df_log)

    # One process per attack x suite (8 in parallel): each suite writes its own runs file.
    def phase_b(attacks):
        return [
            (f"C3_{a}_{s}", run_eval("3", a, "--suites", s), {}) for a in attacks for s in SUITES
        ]

    failed += parallel(phase_b(NEW_ATTACKS))
    failed += parallel(phase_b(OLD_ATTACKS))
    if RUN_COMPONENTS:
        failed += parallel([("components_C3", component_eval("3"), {})])
    stop(df)

    sh(f"cd {REPO} && {py} scripts/score_eval.py {OUT} | tail -40", check=False)
    sh(f"du -sh {WORK}/*", check=False)
    if failed:
        print(f"\nFAILED processes: {failed}  (rerunning the notebook resumes finished episodes)")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
