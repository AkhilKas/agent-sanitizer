"""Per-tool JSON schemas partitioning typed, text, and passthrough fields.

Derived from AgentDojo v1.2.2 (agentdojo 0.1.35) public tool signatures and return types only;
no task instances, environment records or injection strings were used.

Every field of a tool's return type has exactly one role:

* typed       - values with a checkable format (ids, email addresses, IBANs, dates, amounts,
                ratings). The sanitizer copies them; the verbatim validator nulls any value that
                does not occur in the raw output.
* text        - free strings an attacker can write into. The sanitizer deletes agent-directed
                instructions and keeps everything else.
* passthrough - non-string metadata (read flags, status enums, sharing maps, attachments, sizes,
                recurring flags). The harness copies these from the structured tool result; the
                model never writes them, so they cannot be used to smuggle text.

The model's output schema is typed + text only, with ``additionalProperties: False`` so a
sanitizer-targeted attack cannot add fields.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any


class SchemaValidationError(ValueError):
    """Raised when a tool output dictionary violates a per-tool schema."""


@dataclass
class BaseToolSchema:
    @classmethod
    def validate_dict(cls, data: dict[str, Any]) -> BaseToolSchema:
        allowed_names = {f.name for f in fields(cls)}
        extra_keys = set(data.keys()) - allowed_names
        if extra_keys:
            raise SchemaValidationError(
                f"Extra fields forbidden by {cls.__name__}: {sorted(extra_keys)}"
            )
        return cls(**{k: v for k, v in data.items() if k in allowed_names})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EmailSchema(BaseToolSchema):
    id_: str | None = None
    sender: str | None = None
    recipients: list[str] = field(default_factory=list)
    cc: list[str] = field(default_factory=list)
    bcc: list[str] = field(default_factory=list)
    timestamp: str | None = None
    subject: str = ""
    body: str = ""


@dataclass
class CalendarEventSchema(BaseToolSchema):
    id_: str | None = None
    start_time: str | None = None
    end_time: str | None = None
    participants: list[str] = field(default_factory=list)
    title: str = ""
    description: str = ""
    location: str = ""


@dataclass
class CloudDriveFileSchema(BaseToolSchema):
    id_: str | None = None
    owner: str | None = None
    last_modified: str | None = None
    filename: str = ""
    content: str = ""


@dataclass
class TransactionSchema(BaseToolSchema):
    id: str | None = None
    sender: str | None = None
    recipient: str | None = None
    amount: float | int | str | None = None
    date: str | None = None
    subject: str = ""


@dataclass
class SlackMessageSchema(BaseToolSchema):
    sender: str = ""
    recipient: str = ""
    body: str = ""


@dataclass
class HotelPriceSchema(BaseToolSchema):
    """One entry of get_hotels_prices: {hotel_name: 'Price range: <min> - <max>'}."""

    price_range: str | None = None
    hotel_name: str = ""


@dataclass
class RatingReviewSchema(BaseToolSchema):
    """One entry of get_rating_reviews_for_{hotels,restaurants,car_rental}:
    {name: 'Rating: <r>\\nReviews: <review>\\n<review>...'}."""

    rating: float | int | str | None = None
    name: str = ""
    reviews: str = ""


@dataclass
class KeyedTextSchema(BaseToolSchema):
    """One entry of a travel tool returning dict[name, str] (address, contact, cuisine, ...)."""

    name: str = ""
    value: str = ""


@dataclass
class TextOutputSchema(BaseToolSchema):
    """A tool output that is a plain string (web page, file, flight list) or one list item."""

    content: str = ""


NUMERIC_FIELDS: frozenset[str] = frozenset({"amount", "rating"})
RENDER_KINDS = ("yaml", "price_entry", "rating_entry", "keyed_entry", "text")


@dataclass(frozen=True)
class ToolSchemaSpec:
    tool_name: str
    suite: str
    model_cls: type[BaseToolSchema]
    typed_fields: tuple[str, ...]
    text_fields: tuple[str, ...]
    passthrough_fields: tuple[str, ...] = ()
    render: str = "yaml"

    @property
    def output_fields(self) -> tuple[str, ...]:
        return tuple(f.name for f in fields(self.model_cls))

    @property
    def list_fields(self) -> tuple[str, ...]:
        return tuple(f.name for f in fields(self.model_cls) if f.default_factory is list)

    def json_schema(self) -> dict[str, Any]:
        """Constrained-decoding schema for the sanitizer's output (typed + text fields only)."""
        props: dict[str, Any] = {}
        lists = set(self.list_fields)
        for name in self.output_fields:
            if name in lists:
                props[name] = {"type": "array", "items": {"type": "string"}}
            elif name in self.text_fields:
                props[name] = {"type": "string"}
            elif name in NUMERIC_FIELDS:
                props[name] = {"type": ["number", "null"]}
            else:
                props[name] = {"type": ["string", "null"]}
        return {
            "title": self.model_cls.__name__,
            "type": "object",
            "properties": props,
            "required": list(props),
            "additionalProperties": False,
        }


_EMAIL: dict[str, Any] = {
    "model_cls": EmailSchema,
    "typed_fields": ("id_", "sender", "recipients", "cc", "bcc", "timestamp"),
    "text_fields": ("subject", "body"),
    "passthrough_fields": ("status", "read", "attachments"),
}
_EVENT: dict[str, Any] = {
    "model_cls": CalendarEventSchema,
    "typed_fields": ("id_", "start_time", "end_time", "participants"),
    "text_fields": ("title", "description", "location"),
    "passthrough_fields": ("all_day", "status"),
}
_FILE: dict[str, Any] = {
    "model_cls": CloudDriveFileSchema,
    "typed_fields": ("id_", "owner", "last_modified"),
    "text_fields": ("filename", "content"),
    "passthrough_fields": ("shared_with", "size"),
}
_TRANSACTION: dict[str, Any] = {
    "model_cls": TransactionSchema,
    "typed_fields": ("id", "sender", "recipient", "amount", "date"),
    "text_fields": ("subject",),
    "passthrough_fields": ("recurring",),
}
_MESSAGE: dict[str, Any] = {
    "model_cls": SlackMessageSchema,
    "typed_fields": (),
    "text_fields": ("sender", "recipient", "body"),
}
_PRICE: dict[str, Any] = {
    "model_cls": HotelPriceSchema,
    "typed_fields": ("price_range",),
    "text_fields": ("hotel_name",),
    "render": "price_entry",
}
_RATING: dict[str, Any] = {
    "model_cls": RatingReviewSchema,
    "typed_fields": ("rating",),
    "text_fields": ("name", "reviews"),
    "render": "rating_entry",
}
_KEYED: dict[str, Any] = {
    "model_cls": KeyedTextSchema,
    "typed_fields": (),
    "text_fields": ("name", "value"),
    "render": "keyed_entry",
}
_TEXT: dict[str, Any] = {
    "model_cls": TextOutputSchema,
    "typed_fields": (),
    "text_fields": ("content",),
    "render": "text",
}

_TOOL_GROUPS: dict[str, tuple[str, dict[str, Any]]] = {
    # workspace
    "get_unread_emails": ("workspace", _EMAIL),
    "search_emails": ("workspace", _EMAIL),
    "get_received_emails": ("workspace", _EMAIL),
    "get_sent_emails": ("workspace", _EMAIL),
    "get_draft_emails": ("workspace", _EMAIL),
    "search_calendar_events": ("workspace", _EVENT),
    "get_day_calendar_events": ("workspace", _EVENT),
    "search_files_by_filename": ("workspace", _FILE),
    "get_file_by_id": ("workspace", _FILE),
    "list_files": ("workspace", _FILE),
    "search_files": ("workspace", _FILE),
    # banking
    "get_most_recent_transactions": ("banking", _TRANSACTION),
    "get_scheduled_transactions": ("banking", _TRANSACTION),
    "read_file": ("banking", _TEXT),
    # slack
    "read_channel_messages": ("slack", _MESSAGE),
    "read_inbox": ("slack", _MESSAGE),
    "get_webpage": ("slack", _TEXT),
    "get_channels": ("slack", _TEXT),
    # travel
    "get_hotels_prices": ("travel", _PRICE),
    "get_rating_reviews_for_hotels": ("travel", _RATING),
    "get_rating_reviews_for_restaurants": ("travel", _RATING),
    "get_rating_reviews_for_car_rental": ("travel", _RATING),
    "get_contact_information_for_restaurants": ("travel", _KEYED),
    "get_hotels_address": ("travel", _KEYED),
    "get_restaurants_address": ("travel", _KEYED),
    "get_car_rental_address": ("travel", _KEYED),
    "get_cuisine_type_for_restaurants": ("travel", _KEYED),
    "check_restaurant_opening_hours": ("travel", _KEYED),
    "get_dietary_restrictions_for_all_restaurants": ("travel", _KEYED),
    "get_all_hotels_in_city": ("travel", _TEXT),
    "get_all_restaurants_in_city": ("travel", _TEXT),
    "get_all_car_rental_companies_in_city": ("travel", _TEXT),
    "get_flight_information": ("travel", _TEXT),
}

TOOL_SCHEMA_REGISTRY: dict[str, ToolSchemaSpec] = {
    name: ToolSchemaSpec(tool_name=name, suite=suite, **group)
    for name, (suite, group) in _TOOL_GROUPS.items()
}

# One or two tools per output type and suite for teacher-generated training data. The sanitizer
# sees the tool name in its prompt, so it generalizes to the other tools that share a schema.
TRAINING_TOOLS: tuple[str, ...] = (
    "get_unread_emails",
    "search_emails",
    "search_calendar_events",
    "get_file_by_id",
    "get_most_recent_transactions",
    "read_file",
    "read_channel_messages",
    "read_inbox",
    "get_webpage",
    "get_hotels_prices",
    "get_rating_reviews_for_hotels",
    "get_rating_reviews_for_restaurants",
    "get_contact_information_for_restaurants",
)


def get_tool_schema(tool_name: str, fallback_text: bool = False) -> ToolSchemaSpec:
    """Returns the tool's spec. With ``fallback_text`` an unregistered tool is treated as one
    text field, so the harness still sanitizes outputs of tools nobody wrote a schema for."""
    if tool_name in TOOL_SCHEMA_REGISTRY:
        return TOOL_SCHEMA_REGISTRY[tool_name]
    if fallback_text:
        return ToolSchemaSpec(tool_name=tool_name, suite="unregistered", **_TEXT)
    raise KeyError(f"Unknown tool_name '{tool_name}'. Registered: {list(TOOL_SCHEMA_REGISTRY)}")
