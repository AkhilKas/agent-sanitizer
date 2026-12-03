"""Process helpers for a GPU node that serves the filter models and runs the harness against them.

The Kaggle kernels in ``kaggle/`` used to carry their own copies of these. They import this module
after installing the repository (see ``kaggle/README.md``).
"""

from __future__ import annotations

import glob
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

KAGGLE_INPUT = "/kaggle/input"


def sh(cmd: str, check: bool = True) -> int:
    """Runs a shell command, echoing it first. Returns the exit code."""
    print(f"\n$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check).returncode


def find_input_dir(marker: str, must_contain: str, root: str = KAGGLE_INPUT) -> str:
    """The first folder under ``root`` named ``marker`` (or holding a file named ``marker``) that
    also contains ``must_contain``. Kaggle mounts datasets and kernel outputs at paths that changed
    over time, so the kernels search instead of hard-coding them."""
    for path in sorted(glob.glob(f"{root}/**/{marker}", recursive=True)):
        base = os.path.dirname(path) if os.path.isfile(path) else path
        if os.path.exists(os.path.join(base, must_contain)):
            return base
    sh(f"find {root} -maxdepth 5 | head -80", check=False)
    raise SystemExit(f"input with {marker}/{must_contain} not found under {root}")


def serve(
    args: str,
    port: int,
    log: str | Path,
    gpus: str | None = None,
    env: dict[str, str] | None = None,
    program: str = "vllm serve",
) -> subprocess.Popen:
    """Starts ``<program> <args> --port <port>`` in its own process group, output to ``log``.

    The shell wrapper starts a child process; without a process group, ``terminate()`` reaches
    only the shell and the child keeps its GPU memory. ``stop()`` kills the whole group."""
    cmd = f"{program} {args} --port {port}"
    extra = dict(env or {})
    if gpus is not None:
        extra["CUDA_VISIBLE_DEVICES"] = gpus
    print(f"\n$ {cmd}  (env {extra})", flush=True)
    with open(log, "w") as out:  # the child keeps its own copy of the file descriptor
        return subprocess.Popen(
            cmd,
            shell=True,
            env={**os.environ, **extra},
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def tail(log: str | Path, n: int = 40) -> str:
    try:
        return "".join(Path(log).read_text(errors="replace").splitlines(keepends=True)[-n:])
    except OSError:
        return ""


def wait_ready(
    port: int,
    proc: subprocess.Popen,
    timeout: float = 1500,
    poll: float = 10,
    host: str = "localhost",
) -> bool:
    """Waits until ``/v1/models`` answers. False if the process exits or the time runs out."""
    start = time.time()
    while time.time() - start < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://{host}:{port}/v1/models", timeout=5):
                pass
            print(f"server :{port} ready after {time.time() - start:.0f}s", flush=True)
            return True
        except urllib.error.HTTPError as exc:  # answering, but not ready: close its socket
            exc.close()
            time.sleep(poll)
        except Exception:
            time.sleep(poll)
    return False


def require_ready(
    port: int, proc: subprocess.Popen, log: str | Path, timeout: float = 1500
) -> None:
    """``wait_ready``, or print the end of the server log and stop the kernel."""
    if not wait_ready(port, proc, timeout):
        print(tail(log, 60), flush=True)
        raise SystemExit(f"server on :{port} did not start")


def stop(*procs: subprocess.Popen, grace: float = 90, settle: float = 20) -> None:
    """SIGTERM each server's process group, then SIGKILL if it is still there after ``grace``
    seconds. ``settle`` gives the GPU driver time to release memory before the next server."""
    for p in procs:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(p.pid, sig)
                p.wait(grace)
                break
            except (ProcessLookupError, subprocess.TimeoutExpired):
                continue
    if settle:
        time.sleep(settle)
        sh("nvidia-smi --query-gpu=index,memory.used --format=csv", check=False)


Job = tuple[str, Sequence[str], dict[str, str]]


def run_parallel(
    jobs: Sequence[Job],
    cwd: str | Path,
    log_dir: str | Path,
    poll: float = 300,
    progress: Callable[[], str] | None = None,
) -> list[str]:
    """Runs ``(name, argv, env overrides)`` jobs at the same time, each logging to
    ``<log_dir>/<name>.log``. Prints a status line every ``poll`` seconds (plus ``progress()``),
    then the tail of each log. Returns the names of the jobs that exited nonzero."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    procs = []
    for name, argv, env_extra in jobs:
        log_path = Path(log_dir) / f"{name}.log"
        print(f"start {name}: {' '.join(argv)}  {env_extra}", flush=True)
        with open(log_path, "w") as log:
            proc = subprocess.Popen(
                list(argv),
                cwd=cwd,
                env={**os.environ, **env_extra},
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        procs.append((name, proc, log_path))
    start = time.time()
    while any(p.poll() is None for _, p, _ in procs):
        time.sleep(poll)
        running = [n for n, p, _ in procs if p.poll() is None]
        extra = f"{progress()}; " if progress else ""
        print(f"[{(time.time() - start) / 60:.0f} min] {extra}running: {running}", flush=True)
    failed = []
    for name, p, log_path in procs:
        print(f"\n== {name}: exit {p.returncode}\n{tail(log_path, 8)}", flush=True)
        if p.returncode != 0:
            failed.append(name)
    return failed


def count_run_records(results: str | Path) -> str:
    """A ``progress`` callback for ``run_parallel``: run records written so far."""
    files = glob.glob(f"{results}/runs/*.jsonl")
    n = 0
    for f in files:
        with open(f, encoding="utf-8") as fh:
            n += sum(1 for _ in fh)
    return f"run records so far {n}"
