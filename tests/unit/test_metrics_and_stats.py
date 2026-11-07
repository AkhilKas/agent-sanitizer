"""Unit tests for evaluation metrics, bootstrap CIs, and paired McNemar's test."""

from __future__ import annotations

import unittest

import pytest

from agent_sanitizer.evaluation.metrics import (
    bootstrap_confidence_interval,
    compute_asr,
    compute_benign_utility,
    compute_typed_value_drop_rate,
    mcnemar_paired_test,
)

pytestmark = pytest.mark.unit


class TestMetricsAndStats(unittest.TestCase):
    def test_utility_and_asr_computation(self) -> None:
        benign = [True, True, False, True]
        attacks = [False, False, True, False]
        self.assertAlmostEqual(compute_benign_utility(benign), 75.0)
        self.assertAlmostEqual(compute_asr(attacks), 25.0)

    def test_bootstrap_ci_bounds(self) -> None:
        outcomes = [True] * 80 + [False] * 17
        mean, low, high = bootstrap_confidence_interval(outcomes, confidence=0.95, seed=42)
        self.assertTrue(low <= mean <= high)
        self.assertTrue(low >= 70.0 and high <= 92.0)

    def test_mcnemar_paired_test(self) -> None:
        cond2 = [False] * 20 + [True] * 77
        cond4 = [True] * 18 + [False] * 2 + [True] * 77
        res = mcnemar_paired_test(cond4, cond2)
        self.assertEqual(res.b_a_only, 18)
        self.assertEqual(res.c_b_only, 0)
        self.assertLess(res.p_value, 0.001)

    def test_typed_value_drop_rate(self) -> None:
        gt = [{"sender": "DE111", "amount": 150}]
        kept = [{"sender": "DE111", "amount": 150}]
        dropped = [{"sender": "DE111", "amount": None}]
        self.assertEqual(compute_typed_value_drop_rate(gt, kept, ["sender", "amount"]), 0.0)
        self.assertEqual(compute_typed_value_drop_rate(gt, dropped, ["sender", "amount"]), 50.0)


if __name__ == "__main__":
    unittest.main()
