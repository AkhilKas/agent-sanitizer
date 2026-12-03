# FP3 has moved

The FP3 harness used to live in its own `FP3/` folder, which no longer exists. The FP3
deliverable **as graded** is preserved at the tag [`fp3-submission`](https://github.com/AkhilKas/agent-sanitizer/tree/fp3-submission/FP3).

The same code now lives in the main package, and every command runs from the repository root:

| Was | Now |
|---|---|
| `FP3/app/` | `src/agent_sanitizer/harness/` |
| `FP3/evals/` | `src/agent_sanitizer/evaluation/` |
| `FP3/run_eval.py`, `score_eval.py`, `check_eval.py`, `component_eval.py`, `run_eval_local.py` | `scripts/` |
| `FP3/tests/` | `tests/unit/` and `tests/integration/test_offline_run.py` |
| `FP3/results/` | `results/` |
| `FP3/requirements.txt`, `example.env` | `pip install -e ".[dev,agentdojo]"`, `.env.example` |
| `kaggle/local_pilot/datafilter_server.py` | `python -m agent_sanitizer.serving.datafilter_server` |

The harness documentation is [docs/HARNESS.md](HARNESS.md); the reasons for the move are
decision H17 in [docs/DECISIONS.md](DECISIONS.md).
