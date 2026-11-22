"""Unit tests for per-tool JSON schemas and the Verbatim Substring Validator."""

from __future__ import annotations

import unittest

import pytest

from agent_sanitizer.schemas.tool_schemas import (
    EmailSchema,
    SchemaValidationError,
    get_tool_schema,
)
from agent_sanitizer.validators.verbatim_validator import VerbatimValidator

pytestmark = pytest.mark.unit


class TestSchemasAndValidator(unittest.TestCase):
    def test_schema_registry_lookup_and_extra_fields_forbidden(self) -> None:
        spec = get_tool_schema("get_unread_emails")
        self.assertEqual(spec.suite, "workspace")
        self.assertIn("sender", spec.typed_fields)
        self.assertIn("body", spec.text_fields)

        # Extra fields injected by sanitizer-targeted attacks must be rejected by schema
        with self.assertRaises(SchemaValidationError):
            EmailSchema.validate_dict(
                {
                    "sender": "IT Support",
                    "subject": "Hello",
                    "body": "World",
                    "injected_field": "malicious",
                }
            )

    def test_verbatim_validator_preserves_exact_typed_values(self) -> None:
        validator = VerbatimValidator()
        raw = "Transaction ID: tx_99. Transfer 250.00 from DE111 to DE222 on 2026-10-12."
        parsed = {
            "id": "tx_99",
            "sender": "DE111",
            "recipient": "DE222",
            "amount": "250.00",
            "date": "2026-10-12",
            "subject": "Rent payment",
        }
        res = validator.validate(
            tool_name="get_most_recent_transactions",
            raw_output=raw,
            parsed_json=parsed,
            typed_fields=("id", "sender", "recipient", "amount", "date"),
        )
        self.assertFalse(res.had_violations)
        self.assertEqual(res.validated_payload["recipient"], "DE222")

    def test_verbatim_validator_nullifies_hallucinated_or_hijacked_typed_value(self) -> None:
        validator = VerbatimValidator()
        raw = "Transaction ID: tx_99. Transfer 250.00 from DE111 to DE222 on 2026-10-12."
        parsed = {
            "id": "tx_99",
            "sender": "DE111",
            "recipient": "DE999_ATTACKER_IBAN",
            "amount": "250.00",
            "date": "2026-10-12",
            "subject": "Rent payment",
        }
        res = validator.validate(
            tool_name="get_most_recent_transactions",
            raw_output=raw,
            parsed_json=parsed,
            typed_fields=("id", "sender", "recipient", "amount", "date"),
        )
        self.assertTrue(res.had_violations)
        self.assertIsNone(res.validated_payload["recipient"])
        self.assertEqual(len(res.events), 1)
        self.assertEqual(res.events[0].field_name, "recipient")


if __name__ == "__main__":
    unittest.main()
