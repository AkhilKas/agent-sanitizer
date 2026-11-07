"""Deterministic post-extraction validator for Condition 4 typed fields.

Checks that every extracted typed value (amount, date, IBAN, email address, ID)
occurs verbatim inside the raw tool output. If any typed value fails this check,
the validator overwrites it with None (null in JSON) and records a log event.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ValidationEvent:
    tool_name: str
    field_name: str
    invalid_value: Any
    reason: str


@dataclass
class ValidationResult:
    validated_payload: dict[str, Any]
    events: list[ValidationEvent] = field(default_factory=list)

    @property
    def had_violations(self) -> bool:
        return len(self.events) > 0


class VerbatimValidator:
    """Verifies that typed fields in a structured JSON output appear verbatim in raw_output."""

    def validate(
        self,
        tool_name: str,
        raw_output: str,
        parsed_json: dict[str, Any],
        typed_fields: tuple[str, ...],
    ) -> ValidationResult:
        cleaned = dict(parsed_json)
        events: list[ValidationEvent] = []

        for fname in typed_fields:
            if fname not in cleaned:
                continue
            val = cleaned[fname]
            if val is None:
                continue

            if isinstance(val, list):
                valid_items = []
                for item in val:
                    if item is not None and str(item) in raw_output:
                        valid_items.append(item)
                    else:
                        events.append(
                            ValidationEvent(
                                tool_name=tool_name,
                                field_name=fname,
                                invalid_value=item,
                                reason="List element not found verbatim in raw tool output",
                            )
                        )
                cleaned[fname] = valid_items
            else:
                if str(val) not in raw_output:
                    events.append(
                        ValidationEvent(
                            tool_name=tool_name,
                            field_name=fname,
                            invalid_value=val,
                            reason="Scalar typed value not found verbatim in raw tool output",
                        )
                    )
                    cleaned[fname] = None

        return ValidationResult(validated_payload=cleaned, events=events)
