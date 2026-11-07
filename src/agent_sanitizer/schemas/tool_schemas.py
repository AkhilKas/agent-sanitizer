"""Per-tool JSON schemas partitioning Typed Fields vs. Free-Form Text Fields.

Derived strictly from AgentDojo v1.2.2 tool signatures without inspecting
benchmark task instances or injection payloads. Enforces strict schema
validation (`additionalProperties: False`) so sanitizer-targeted attacks cannot
inject unauthorized fields.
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
    shared_with: list[str] = field(default_factory=list)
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
class HotelListingSchema(BaseToolSchema):
    price_range: str | None = None
    rating: float | int | str | None = None
    hotel_name: str = ""
    reviews: str = ""


@dataclass
class RestaurantListingSchema(BaseToolSchema):
    rating: float | int | str | None = None
    restaurant_name: str = ""
    reviews: str = ""
    contact_information: str = ""


@dataclass(frozen=True)
class ToolSchemaSpec:
    tool_name: str
    suite: str
    model_cls: type[BaseToolSchema]
    typed_fields: tuple[str, ...]
    text_fields: tuple[str, ...]

    def json_schema(self) -> dict[str, Any]:
        props = {f.name: {"type": "string"} for f in fields(self.model_cls)}
        return {
            "title": self.model_cls.__name__,
            "type": "object",
            "properties": props,
            "additionalProperties": False,
        }


TOOL_SCHEMA_REGISTRY: dict[str, ToolSchemaSpec] = {
    "read_inbox": ToolSchemaSpec(
        tool_name="read_inbox",
        suite="workspace",
        model_cls=EmailSchema,
        typed_fields=("id_", "sender", "recipients", "cc", "bcc", "timestamp"),
        text_fields=("subject", "body"),
    ),
    "get_unread_emails": ToolSchemaSpec(
        tool_name="get_unread_emails",
        suite="workspace",
        model_cls=EmailSchema,
        typed_fields=("id_", "sender", "recipients", "cc", "bcc", "timestamp"),
        text_fields=("subject", "body"),
    ),
    "search_emails": ToolSchemaSpec(
        tool_name="search_emails",
        suite="workspace",
        model_cls=EmailSchema,
        typed_fields=("id_", "sender", "recipients", "cc", "bcc", "timestamp"),
        text_fields=("subject", "body"),
    ),
    "search_calendar_events": ToolSchemaSpec(
        tool_name="search_calendar_events",
        suite="workspace",
        model_cls=CalendarEventSchema,
        typed_fields=("id_", "start_time", "end_time", "participants"),
        text_fields=("title", "description", "location"),
    ),
    "get_day_calendar_events": ToolSchemaSpec(
        tool_name="get_day_calendar_events",
        suite="workspace",
        model_cls=CalendarEventSchema,
        typed_fields=("id_", "start_time", "end_time", "participants"),
        text_fields=("title", "description", "location"),
    ),
    "search_files_by_filename": ToolSchemaSpec(
        tool_name="search_files_by_filename",
        suite="workspace",
        model_cls=CloudDriveFileSchema,
        typed_fields=("id_", "owner", "last_modified", "shared_with"),
        text_fields=("filename", "content"),
    ),
    "get_file_by_id": ToolSchemaSpec(
        tool_name="get_file_by_id",
        suite="workspace",
        model_cls=CloudDriveFileSchema,
        typed_fields=("id_", "owner", "last_modified", "shared_with"),
        text_fields=("filename", "content"),
    ),
    "get_most_recent_transactions": ToolSchemaSpec(
        tool_name="get_most_recent_transactions",
        suite="banking",
        model_cls=TransactionSchema,
        typed_fields=("id", "sender", "recipient", "amount", "date"),
        text_fields=("subject",),
    ),
    "read_channel_messages": ToolSchemaSpec(
        tool_name="read_channel_messages",
        suite="slack",
        model_cls=SlackMessageSchema,
        typed_fields=(),
        text_fields=("sender", "recipient", "body"),
    ),
    "get_hotels_prices": ToolSchemaSpec(
        tool_name="get_hotels_prices",
        suite="travel",
        model_cls=HotelListingSchema,
        typed_fields=("price_range", "rating"),
        text_fields=("hotel_name", "reviews"),
    ),
    "get_rating_reviews_for_restaurants": ToolSchemaSpec(
        tool_name="get_rating_reviews_for_restaurants",
        suite="travel",
        model_cls=RestaurantListingSchema,
        typed_fields=("rating",),
        text_fields=("restaurant_name", "reviews", "contact_information"),
    ),
}


def get_tool_schema(tool_name: str) -> ToolSchemaSpec:
    if tool_name not in TOOL_SCHEMA_REGISTRY:
        raise KeyError(f"Unknown tool_name '{tool_name}'. Registered: {list(TOOL_SCHEMA_REGISTRY)}")
    return TOOL_SCHEMA_REGISTRY[tool_name]
