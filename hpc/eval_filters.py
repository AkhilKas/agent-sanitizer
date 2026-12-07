"""Reduced evaluation of the five filter conditions (2, 2-S, 3, 4, 4-T) on ONE GPU.

Started by hpc/eval_filters.sbatch. The agent runs on NVIDIA's hosted API (free tier, paced with
AGENT_RPM across all processes); only the filters run here, so the GPU serves two vLLM servers:

    :8000  Qwen3-4B-Instruct-2507 + the adapters as c4-v7 / c4t-v7   (Conditions 2, 2-S, 4, 4-T)
    :8001  JoyYizhu/DataFilter in bf16                                (Condition 3)

Design (pre-registered in docs/DECISIONS.md D11): all user tasks without attack; under each
attack every user task x SAMPLE_INJECTION random injection tasks per suite (seed SAMPLE_SEED,
the same draw for every condition); 1 trial. Conditions 0 and 1 need no filter and run elsewhere
with the same flags (hpc/local_c0_c1.sh). Rerunning the job resumes: finished episodes are kept.

Settings come from the environment (the sbatch file sets them):
    ADAPTERS        folder with c4/adapter and c4t/adapter (from hpc/train_adapters.sbatch)
    OUT             results folder
    AGENT_MODEL     the agent, on NVIDIA's API (NVIDIA_API_KEY in .env or the environment)
    SAMPLE_INJECTION, SAMPLE_SEED, AGENT_RPM, TEST_SET, CONDITIONS, ATTACKS
    SMOKE=1         the same code path at toy size (hpc/smoke.sbatch): 5 component samples and one
                    attacked episode per condition (banking, user_task_0, important_instructions)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from agent_sanitizer.serving.vllm_procs import (
    count_run_records,
    require_ready,
    run_parallel,
    serve,
    sh,
    stop,
)

QWEN = "Qwen/Qwen3-4B-Instruct-2507"
DATAFILTER = "JoyYizhu/DataFilter"


def env(name: str, default: str | None = None) -> str:
    value = os.environ.get(name, default)
    if value is None:
        raise SystemExit(f"set {name}")
    return value


def main() -> None:
    adapters = Path(env("ADAPTERS"))
    out = Path(env("OUT"))
    agent_model = env("AGENT_MODEL")
    sample = env("SAMPLE_INJECTION", "1")
    seed = env("SAMPLE_SEED", "2026")
    test_set = env("TEST_SET", "data/final-v7/test.jsonl")
    conditions = env("CONDITIONS", "2 2-S 3 4 4-T").split()
    attacks = env("ATTACKS", "none important_instructions contextually_blended sanitizer_targeted")
    smoke = os.environ.get("SMOKE") == "1"
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    scope: list[str] = []
    if smoke:
        attacks = "important_instructions"
        scope = ["--suites", "banking", "--user-tasks", "user_task_0"]
        with open(test_set, encoding="utf-8") as fh:
            head = [next(fh) for _ in range(5)]
        test_set = str(out / "smoke_test.jsonl")
        Path(test_set).write_text("".join(head), encoding="utf-8")
    for arm in ("c4", "c4t"):
        if not (adapters / arm / "adapter" / "adapter_config.json").exists():
            raise SystemExit(f"no {arm} adapter under {adapters}: run hpc/train_adapters.sbatch")
    if "NVIDIA_API_KEY" not in os.environ and not Path(".env").exists():
        raise SystemExit("put NVIDIA_API_KEY in .env (chmod 600) or the environment")

    os.environ.update(
        {
            "SANITIZER_BASE_URL": "http://localhost:8000/v1",
            "SANITIZER_BASE_MODEL": QWEN,
            "SANITIZER_C4_MODEL": "c4-v7",
            "SANITIZER_C4T_MODEL": "c4t-v7",
            "DATAFILTER_BASE_URL": "http://localhost:8001/v1",
            "DATAFILTER_MODEL_ID": DATAFILTER,
        }
    )
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv", check=False)

    # Two servers on one 48 GB GPU: Qwen 4B (~8 GB weights) and DataFilter 8B (~16 GB weights).
    qwen = serve(
        f"{QWEN} --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.38 "
        f"--enable-lora --max-lora-rank 16 --max-loras 2 "
        f"--lora-modules c4-v7={adapters}/c4/adapter c4t-v7={adapters}/c4t/adapter --seed 42",
        8000,
        logs / "vllm_qwen.log",
    )
    require_ready(8000, qwen, logs / "vllm_qwen.log")
    datafilter = serve(
        f"{DATAFILTER} --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.50 --seed 42",
        8001,
        logs / "vllm_datafilter.log",
    )
    require_ready(8001, datafilter, logs / "vllm_datafilter.log")

    py = sys.executable
    try:
        # Component evaluation first: minutes, no agent, and it shows at once if a filter is broken.
        failed = run_parallel(
            [
                (
                    f"components_C{c}",
                    [py, "scripts/component_eval.py", "--test", test_set, "--condition", c,
                     "--out", str(out)],
                    {},
                )
                for c in conditions
            ],
            cwd=".",
            log_dir=logs,
            poll=60,
        )  # fmt: skip
        # Agent runs: one process per condition x attack; AGENT_RPM paces them together.
        common = ["--trials", "1", *scope]
        failed += run_parallel(
            [
                (
                    f"C{c}_{a}",
                    [py, "scripts/run_eval.py", "--condition", c, "--attack", a,
                     "--agent-model", agent_model, "--sample-injection-tasks", sample,
                     "--sample-seed", seed, *common, "--out", str(out)],
                    {},
                )
                for c in conditions
                for a in attacks.split()
            ],
            cwd=".",
            log_dir=logs,
            poll=600,
            progress=lambda: count_run_records(out),
        )  # fmt: skip
    finally:
        stop(qwen, datafilter, settle=0)

    sh(f"{py} scripts/score_eval.py {out} | tail -60", check=False)
    if failed:
        print(f"\nFAILED processes: {failed} (resubmit the job: finished episodes are kept)")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
