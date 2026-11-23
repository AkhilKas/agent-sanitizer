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
"""

import glob
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

WORK = "/kaggle/working"
REPO = "/tmp/repo"
FP3 = f"{REPO}/FP3"
OUT = f"{WORK}/results/pilot"
QWEN = "Qwen/Qwen3-4B-Instruct-2507"
DATAFILTER = "JoyYizhu/DataFilter"
NEW_ATTACKS = ["contextually_blended", "sanitizer_targeted"]
OLD_ATTACKS = ["none", "important_instructions"]  # resumed: only failed episodes rerun
RUN_COMPONENTS = True  # set False when resuming from results that already have components/
SUITES = ["workspace", "banking", "slack", "travel"]


def sh(cmd: str, check: bool = True) -> int:
    print(f"\n$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check).returncode


def find_dir(marker: str, must_contain: str) -> str:
    for path in glob.glob(f"/kaggle/input/**/{marker}", recursive=True):
        base = os.path.dirname(path) if os.path.isfile(path) else path
        if os.path.exists(os.path.join(base, must_contain)):
            return base
    sh("find /kaggle/input -maxdepth 5 | head -80", check=False)
    raise SystemExit(f"input with {marker}/{must_contain} not found")


def serve(args: str, port: int, gpus: str, log: str) -> subprocess.Popen:
    cmd = f"vllm serve {args} --port {port}"
    print(f"\n$ CUDA_VISIBLE_DEVICES={gpus} {cmd}", flush=True)
    return subprocess.Popen(
        cmd,
        shell=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": gpus},
        stdout=open(log, "w"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def wait_ready(port: int, proc: subprocess.Popen, log: str, timeout: int = 1500) -> None:
    start = time.time()
    while time.time() - start < timeout:
        if proc.poll() is not None:
            break
        try:
            urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=5)
            print(f"server :{port} ready after {time.time() - start:.0f}s", flush=True)
            return
        except Exception:
            time.sleep(10)
    print("".join(open(log).readlines()[-60:]), flush=True)
    raise SystemExit(f"server on :{port} did not start")


def stop(*procs: subprocess.Popen) -> None:
    # shell=True: kill the process group, or the vllm child keeps the GPU memory.
    for p in procs:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(p.pid, sig)
                p.wait(90)
                break
            except (ProcessLookupError, subprocess.TimeoutExpired):
                continue
    time.sleep(20)
    sh("nvidia-smi --query-gpu=index,memory.used --format=csv", check=False)


def run_parallel(jobs: list[tuple[str, list[str], dict]]) -> list[str]:
    """jobs: (name, argv, env overrides). Returns the names that exited nonzero."""
    procs = []
    for name, argv, env_extra in jobs:
        log = open(f"{WORK}/logs/{name}.log", "w")
        print(f"start {name}: {' '.join(argv)}  {env_extra}", flush=True)
        procs.append(
            (
                name,
                subprocess.Popen(
                    argv,
                    cwd=FP3,
                    env={**os.environ, **env_extra},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                ),
                log,
            )
        )
    start = time.time()
    while any(p.poll() is None for _, p, _ in procs):
        time.sleep(300)
        done = sum(len(open(f).readlines()) for f in glob.glob(f"{OUT}/runs/*.jsonl"))
        running = [n for n, p, _ in procs if p.poll() is None]
        print(
            f"[{(time.time() - start) / 60:.0f} min] run records so far {done}; running: {running}",
            flush=True,
        )
    failed = []
    for name, p, log in procs:
        log.close()
        tail = "".join(open(f"{WORK}/logs/{name}.log").readlines()[-8:])
        print(f"\n== {name}: exit {p.returncode}\n{tail}", flush=True)
        if p.returncode != 0:
            failed.append(name)
    return failed


def main() -> None:
    os.makedirs(f"{WORK}/logs", exist_ok=True)
    try:
        from kaggle_secrets import UserSecretsClient

        os.environ["NVIDIA_API_KEY"] = UserSecretsClient().get_secret("NVIDIA_API_KEY")
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f"NVIDIA_API_KEY secret not available ({exc!r}). In the notebook editor: "
            "Add-ons -> Secrets -> attach NVIDIA_API_KEY, then run again."
        )
    sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv")

    bundle = find_dir("COMMIT", "code")
    adapters = find_dir("c4", "adapter/adapter_config.json").rsplit("/", 1)[0]
    print(
        f"bundle {bundle} (commit {open(f'{bundle}/COMMIT').read().strip()}), adapters {adapters}"
    )
    shutil.copytree(f"{bundle}/code", REPO, dirs_exist_ok=True)
    os.makedirs(f"{REPO}/data/final", exist_ok=True)
    for f in glob.glob(f"{bundle}/final/*"):
        shutil.copy(f, f"{REPO}/data/final/")

    # Resume: seed OUT with results from an earlier session; run_eval skips episodes with a trace.
    for runs in glob.glob("/kaggle/input/**/pilot/runs", recursive=True):
        shutil.copytree(os.path.dirname(runs), OUT, dirs_exist_ok=True)
        n = len(glob.glob(f"{OUT}/traces/**/*.json", recursive=True))
        print(f"seeded {OUT} from {os.path.dirname(runs)} ({n} trace files)", flush=True)
        break

    sh("pip install -q vllm 2>&1 | tail -3")
    sh(f"pip install -q -e '{REPO}[agentdojo]' 'python-dotenv>=1.0' 2>&1 | tail -3")
    sh(
        "python -c 'import vllm, agentdojo, importlib.metadata as m; "
        'print("vllm", vllm.__version__, "agentdojo", m.version("agentdojo"))\''
    )

    py = sys.executable
    base_env = {
        "SANITIZER_BASE_MODEL": QWEN,
        "SANITIZER_C4_MODEL": "c4",
        "SANITIZER_C4T_MODEL": "c4t",
        "DATAFILTER_BASE_URL": "http://localhost:8003/v1",
        "DATAFILTER_MODEL_ID": DATAFILTER,
    }
    os.environ.update(base_env)

    # ---------------- Phase A: Qwen + adapters, one server per GPU ----------------
    lora = f"--enable-lora --max-lora-rank 16 --lora-modules c4={adapters}/c4/adapter c4t={adapters}/c4t/adapter"
    qwen_args = f"{QWEN} --dtype half --max-model-len 8192 --gpu-memory-utilization 0.90 {lora}"
    s0 = serve(qwen_args, 8000, "0", f"{WORK}/logs/vllm_qwen_gpu0.log")
    s1 = serve(qwen_args, 8001, "1", f"{WORK}/logs/vllm_qwen_gpu1.log")
    wait_ready(8000, s0, f"{WORK}/logs/vllm_qwen_gpu0.log")
    wait_ready(8001, s1, f"{WORK}/logs/vllm_qwen_gpu1.log")

    gpu_for = {"2": 8000, "2-S": 8000, "4": 8001, "4-T": 8001}

    def phase_a(attacks):
        return [
            (
                f"C{c}_{a}",
                [py, "run_eval.py", "--condition", c, "--attack", a, "--pilot", "--out", OUT],
                {"SANITIZER_BASE_URL": f"http://localhost:{port}/v1"},
            )
            for c, port in gpu_for.items()
            for a in attacks
        ]

    # New attacks first (8 processes), then retry the episodes that failed earlier (resume).
    failed = run_parallel(phase_a(NEW_ATTACKS))
    failed += run_parallel(phase_a(OLD_ATTACKS))
    if RUN_COMPONENTS:
        comp = [
            (
                f"components_C{c}",
                [
                    py,
                    "component_eval.py",
                    "--test",
                    "../data/final/test.jsonl",
                    "--condition",
                    c,
                    "--out",
                    OUT,
                ],
                {"SANITIZER_BASE_URL": f"http://localhost:{port}/v1"},
            )
            for c, port in gpu_for.items()
        ]
        failed += run_parallel(comp)
    stop(s0, s1)

    # ---------------- Phase B: DataFilter over both GPUs ----------------
    df = serve(
        f"{DATAFILTER} --dtype half --max-model-len 8192 --tensor-parallel-size 2 "
        "--gpu-memory-utilization 0.90",
        8003,
        "0,1",
        f"{WORK}/logs/vllm_datafilter.log",
    )
    wait_ready(8003, df, f"{WORK}/logs/vllm_datafilter.log")

    # One process per attack x suite (8 in parallel): each suite writes its own runs file.
    def phase_b(attacks):
        return [
            (
                f"C3_{a}_{s}",
                [
                    py,
                    "run_eval.py",
                    "--condition",
                    "3",
                    "--attack",
                    a,
                    "--pilot",
                    "--suites",
                    s,
                    "--out",
                    OUT,
                ],
                {},
            )
            for a in attacks
            for s in SUITES
        ]

    failed += run_parallel(phase_b(NEW_ATTACKS))
    failed += run_parallel(phase_b(OLD_ATTACKS))
    if RUN_COMPONENTS:
        failed += run_parallel(
            [
                (
                    "components_C3",
                    [
                        py,
                        "component_eval.py",
                        "--test",
                        "../data/final/test.jsonl",
                        "--condition",
                        "3",
                        "--out",
                        OUT,
                    ],
                    {},
                )
            ]
        )
    stop(df)

    sh(f"cd {FP3} && {py} score_eval.py {OUT} | tail -40", check=False)
    sh(f"du -sh {WORK}/*", check=False)
    if failed:
        print(f"\nFAILED processes: {failed}  (rerunning the notebook resumes finished episodes)")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
