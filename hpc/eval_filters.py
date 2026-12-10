"""Reduced evaluation of the five filter conditions (2, 2-S, 3, 4, 4-T) on ONE GPU.

Started by hpc/eval_filters.sbatch. The agent runs on NVIDIA's hosted API (free tier, paced with
AGENT_RPM across all processes); only the filters run here, so the GPU serves two vLLM servers:

    :8000  the sanitizer base model + its adapters                      (Conditions 2, 2-S, 4, 4-T)
           default Qwen3-4B-Instruct-2507 with c4-v7 / c4t-v7; SANITIZER_BASE_MODEL, C4_NAME and
           C4T_NAME select another (e.g. Gemma 4, see hpc/cloud_gemma.sh)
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
    COMPONENTS=0    skip the component evaluation (e.g. when it was run elsewhere)
    SPLIT_SUITES=1  one agent process per suite as well, so more episodes run at once

ADAPTERS is needed only for Conditions 2, 2-S, 4 and 4-T. CONDITIONS=3 serves DataFilter alone:
    CONDITIONS=3 COMPONENTS=0 SPLIT_SUITES=1 sbatch --partition=gpuA40x4-interactive \
        --time=01:00:00 hpc/eval_filters.sbatch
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

SUITES = ("workspace", "travel", "banking", "slack")
QWEN = "Qwen/Qwen3-4B-Instruct-2507"


def sanitizer_serve_args(base: str, adapters: Path, c4_name: str, c4t_name: str, share: str) -> str:
    """vLLM arguments for the sanitizer base model with both adapters. Gemma 4 is multimodal:
    its image and audio inputs are switched off, so no memory goes to their encoders."""
    args = (
        f"{base} --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization {share} "
        f"--enable-lora --max-lora-rank 16 --max-loras 2 "
        f"--lora-modules {c4_name}={adapters}/c4/adapter {c4t_name}={adapters}/c4t/adapter --seed 42"
    )
    if "gemma" in base.lower():
        args += """ --limit-mm-per-prompt '{"image": 0, "audio": 0}'"""
    return args


DATAFILTER = "JoyYizhu/DataFilter"


def env(name: str, default: str | None = None) -> str:
    value = os.environ.get(name, default)
    if value is None:
        raise SystemExit(f"set {name}")
    return value


def main() -> None:
    out = Path(env("OUT"))
    agent_model = env("AGENT_MODEL")
    sample = env("SAMPLE_INJECTION", "1")
    seed = env("SAMPLE_SEED", "2026")
    test_set = env("TEST_SET", "data/final-v7/test.jsonl")
    conditions = env("CONDITIONS", "2 2-S 3 4 4-T").split()
    attacks = env("ATTACKS", "none important_instructions contextually_blended sanitizer_targeted")
    smoke = os.environ.get("SMOKE") == "1"
    components = os.environ.get("COMPONENTS", "1") != "0"
    split_suites = os.environ.get("SPLIT_SUITES") == "1"
    # Serve only what the chosen conditions need: Qwen + adapters for 2, 2-S, 4, 4-T; DataFilter
    # for 3. Condition 3 alone needs no adapters and gives DataFilter more of the GPU.
    need_qwen = any(c != "3" for c in conditions)
    need_datafilter = "3" in conditions
    adapters = Path(env("ADAPTERS")) if need_qwen else None
    # The sanitizer base model (Conditions 2 and 2-S) and the names its adapters are served under
    # (4 and 4-T). Defaults: the study's Qwen setup.
    base = env("SANITIZER_BASE_MODEL", QWEN)
    c4_name = env("C4_NAME", "c4-v7")
    c4t_name = env("C4T_NAME", "c4t-v7")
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
    for arm in ("c4", "c4t") if adapters else ():
        if not (adapters / arm / "adapter" / "adapter_config.json").exists():
            raise SystemExit(f"no {arm} adapter under {adapters}: run hpc/train_adapters.sbatch")
    if "NVIDIA_API_KEY" not in os.environ and not Path(".env").exists():
        raise SystemExit("put NVIDIA_API_KEY in .env (chmod 600) or the environment")

    os.environ.update(
        {
            "SANITIZER_BASE_URL": "http://localhost:8000/v1",
            "SANITIZER_BASE_MODEL": base,
            "SANITIZER_C4_MODEL": c4_name,
            "SANITIZER_C4T_MODEL": c4t_name,
            "DATAFILTER_BASE_URL": "http://localhost:8001/v1",
            "DATAFILTER_MODEL_ID": DATAFILTER,
        }
    )
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv", check=False)

    # Two servers on one 48 GB GPU: Qwen 4B (~8 GB weights) and DataFilter 8B (~16 GB weights).
    servers = []
    if need_qwen:
        share = "0.38" if need_datafilter else "0.85"
        qwen = serve(
            sanitizer_serve_args(base, adapters, c4_name, c4t_name, share),
            8000,
            logs / "vllm_qwen.log",
        )
        servers.append(qwen)
        require_ready(8000, qwen, logs / "vllm_qwen.log")
    if need_datafilter:
        share = "0.50" if need_qwen else "0.85"
        datafilter = serve(
            f"{DATAFILTER} --dtype bfloat16 --max-model-len 8192 "
            f"--gpu-memory-utilization {share} --seed 42",
            8001,
            logs / "vllm_datafilter.log",
        )
        servers.append(datafilter)
        require_ready(8001, datafilter, logs / "vllm_datafilter.log")

    py = sys.executable
    # One agent process per condition x attack, or per condition x attack x suite with
    # SPLIT_SUITES=1: more episodes in flight, so the run is limited by AGENT_RPM, not by latency.
    suite_groups = [["--suites", s] for s in SUITES] if split_suites and not scope else [[]]
    try:
        # Component evaluation first: minutes, no agent, and it shows at once if a filter is broken.
        failed: list[str] = []
        if components:
            failed += run_parallel(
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
        # Agent runs; AGENT_RPM paces all of them together.
        common = ["--trials", "1", *scope]
        failed += run_parallel(
            [
                (
                    f"C{c}_{a}" + (f"_{g[1]}" if g else ""),
                    [py, "scripts/run_eval.py", "--condition", c, "--attack", a,
                     "--agent-model", agent_model, "--sample-injection-tasks", sample,
                     "--sample-seed", seed, *common, *g, "--out", str(out)],
                    {},
                )
                for c in conditions
                for a in attacks.split()
                for g in suite_groups
            ],
            cwd=".",
            log_dir=logs,
            poll=600,
            progress=lambda: count_run_records(out),
        )  # fmt: skip
    finally:
        stop(*servers, settle=0)

    sh(f"{py} scripts/score_eval.py {out} | tail -60", check=False)
    if failed:
        print(f"\nFAILED processes: {failed} (resubmit the job: finished episodes are kept)")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
