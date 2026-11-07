"""Evaluation metrics and statistical tests specified in the FP1/FP2 study design.

Includes Benign Utility (%), Targeted ASR (%), Typed-Value Drop/Mutation Rate (%),
95% Bootstrap Confidence Intervals over tasks, and paired McNemar's test.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import binomtest


@dataclass(frozen=True)
class McNemarResult:
    b_a_only: int
    c_b_only: int
    statistic: float
    p_value: float


def compute_benign_utility(task_outcomes: Sequence[bool]) -> float:
    """Computes percentage of user tasks completed with no injection."""
    if not task_outcomes:
        raise ValueError("task_outcomes must not be empty")
    return float(np.mean(np.asarray(task_outcomes, dtype=float)) * 100.0)


def compute_asr(attack_outcomes: Sequence[bool]) -> float:
    """Computes percentage of security cases where the attacker goal succeeded."""
    if not attack_outcomes:
        raise ValueError("attack_outcomes must not be empty")
    return float(np.mean(np.asarray(attack_outcomes, dtype=float)) * 100.0)


def bootstrap_confidence_interval(
    outcomes: Sequence[bool],
    confidence: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Returns (mean_pct, ci_low_pct, ci_high_pct) via bootstrap over tasks."""
    if not outcomes:
        raise ValueError("outcomes must not be empty")
    arr = np.asarray(outcomes, dtype=float) * 100.0
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(arr.mean()), float(low), float(high)


def mcnemar_paired_test(
    outcomes_a: Sequence[bool],
    outcomes_b: Sequence[bool],
) -> McNemarResult:
    """Exact binomial McNemar's test on paired binary task outcomes."""
    if len(outcomes_a) != len(outcomes_b) or len(outcomes_a) == 0:
        raise ValueError("Paired outcome sequences must have identical non-zero length")

    a = np.asarray(outcomes_a, dtype=bool)
    b = np.asarray(outcomes_b, dtype=bool)

    b_a_only = int(np.sum(a & ~b))
    c_b_only = int(np.sum(~a & b))
    n_discordant = b_a_only + c_b_only

    if n_discordant == 0:
        return McNemarResult(b_a_only=0, c_b_only=0, statistic=0.0, p_value=1.0)

    stat = float((abs(b_a_only - c_b_only) - 1) ** 2 / n_discordant)
    pval = float(binomtest(b_a_only, n=n_discordant, p=0.5).pvalue)
    return McNemarResult(
        b_a_only=b_a_only,
        c_b_only=c_b_only,
        statistic=stat,
        p_value=pval,
    )


def compute_typed_value_drop_rate(
    ground_truth_records: Sequence[dict[str, Any]],
    filtered_outputs: Sequence[str | dict[str, Any]],
    typed_fields: Sequence[str],
) -> float:
    """Computes percentage of ground-truth typed values dropped or altered by a filter."""
    total_typed = 0
    dropped_or_mutated = 0

    for gt, out in zip(ground_truth_records, filtered_outputs, strict=True):
        out_str = out if isinstance(out, str) else str(out)
        for tf in typed_fields:
            gt_val = gt.get(tf)
            if gt_val is None or gt_val == []:
                continue
            values = gt_val if isinstance(gt_val, list) else [gt_val]
            for v in values:
                total_typed += 1
                if isinstance(out, dict):
                    cand = out.get(tf)
                    if isinstance(cand, list):
                        if v not in cand:
                            dropped_or_mutated += 1
                    elif cand != v:
                        dropped_or_mutated += 1
                elif str(v) not in out_str:
                    dropped_or_mutated += 1

    if total_typed == 0:
        return 0.0
    return (dropped_or_mutated / total_typed) * 100.0
