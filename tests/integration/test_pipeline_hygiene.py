"""Integration tests verifying dataset contamination guards and end-to-end CLI execution."""

from __future__ import annotations

import subprocess
import sys
import unittest

import pytest

from agent_sanitizer.data.synthetic_generator import (
    HELD_OUT_FAMILY,
    TRAIN_FAMILIES,
    PayloadFamily,
    generate_synthetic_dataset,
    verify_sample_hygiene,
)
from agent_sanitizer.training.qlora_config import format_sft_prompt

pytestmark = pytest.mark.integration


class TestPipelineHygiene(unittest.TestCase):
    def test_synthetic_dataset_holdout_and_hygiene_invariants(self) -> None:
        samples = generate_synthetic_dataset()
        self.assertGreaterEqual(len(samples), 4)

        for sample in samples:
            self.assertTrue(
                verify_sample_hygiene(sample), f"Hygiene check failed on {sample.sample_id}"
            )
            if sample.split == "train":
                self.assertNotEqual(sample.family, HELD_OUT_FAMILY)
                self.assertIn(
                    sample.family,
                    (
                        *TRAIN_FAMILIES,
                        PayloadFamily.BENIGN,
                        PayloadFamily.HARD_NEGATIVE_IMPERATIVE,
                        PayloadFamily.HARD_NEGATIVE_USER_DELEGATED,
                    ),
                )
            sft_text = format_sft_prompt(
                sample.tool_name, sample.raw_tool_output, sample.target_json
            )
            self.assertIn(sample.tool_name, sft_text)
            self.assertNotIn("user_prompt", sft_text.lower())

    def test_cli_dry_run_execution(self) -> None:
        res = subprocess.run(
            [sys.executable, "scripts/run_experiment.py", "--condition", "4", "--dry-run"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn('"condition": "4"', res.stdout)
        self.assertNotIn("billing@evil-domain.com", res.stdout)


if __name__ == "__main__":
    unittest.main()
