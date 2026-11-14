"""Split a structured AgentDojo tool result into per-record views, and join sanitized records.

The sanitizer works one record at a time (docs/DECISIONS.md, D3): a list of emails becomes one
call per email, a travel dict {name: text} becomes one call per entry. Each record is formatted
with the ``fmt`` callable, which the AgentDojo element sets to agentdojo's own
``tool_result_to_str``, so the sanitizer reads exactly what the agent would have read. This
module has no agentdojo import so it can be unit-tested in CI.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from agent_sanitizer.schemas.tool_schemas import ToolSchemaSpec, get_tool_schema

ENTRY_RENDERS = frozenset({"price_entry", "rating_entry", "keyed_entry"})


@dataclass
class RecordView:
    tool_name: str  # schema to sanitize with (``<tool>.text`` = plain-text fallback)
    raw: str  # the record exactly as AgentDojo formats it
    passthrough: dict[str, Any] = field(default_factory=dict)


def _dump(item: Any) -> Any:
    return item.model_dump(mode="json") if hasattr(item, "model_dump") else item


def _view(tool_name: str, spec: ToolSchemaSpec, item: Any, fmt: Callable[[Any], str]) -> RecordView:
    if isinstance(item, str) and spec.render != "text":
        # e.g. an email tool returning an error string: sanitize it as plain text
        return RecordView(f"{tool_name}.text", item)
    raw = item if isinstance(item, str) else fmt(item)
    dumped = _dump(item)
    passthrough = (
        {k: dumped[k] for k in spec.passthrough_fields if k in dumped}
        if isinstance(dumped, dict)
        else {}
    )
    return RecordView(tool_name, raw, passthrough)


def split_tool_result(
    tool_name: str, result: Any, fmt: Callable[[Any], str]
) -> tuple[str, list[RecordView]]:
    """Returns ``(shape, records)`` with shape in {"list", "dict_entries", "single", "scalar"}.

    Scalars (numbers, booleans, None) cannot carry instructions and are not sanitized.
    """
    if result is None or isinstance(result, bool | int | float):
        return "scalar", []
    spec = get_tool_schema(tool_name, fallback_text=True)
    if isinstance(result, list):
        return "list", [_view(tool_name, spec, item, fmt) for item in result]
    if isinstance(result, dict) and spec.render in ENTRY_RENDERS:
        return "dict_entries", [RecordView(tool_name, fmt({k: v})) for k, v in result.items()]
    return "single", [_view(tool_name, spec, result, fmt)]


def _yaml_list_item(text: str) -> str:
    lines = text.splitlines() or [""]
    return "\n".join(["- " + lines[0], *("  " + line for line in lines[1:])])


def join_records(
    shape: str, outputs: list[Any], json_mode: bool, passthroughs: list[dict[str, Any]]
) -> str:
    """Rebuilds what the agent reads from the per-record sanitizer outputs.

    JSON conditions: a JSON object (single) or array (list / dict entries), with the passthrough
    fields merged back. Text conditions: the records re-assembled in AgentDojo's own layout (a
    YAML list, or one Python dict for travel entries).
    """
    if json_mode:
        objs = [{**out, **pt} for out, pt in zip(outputs, passthroughs, strict=True)]
        if shape == "single":
            return json.dumps(objs[0], ensure_ascii=False)
        return json.dumps(objs, ensure_ascii=False)
    texts = [str(o) for o in outputs]
    if shape == "single":
        return texts[0]
    if shape == "dict_entries":
        merged: dict[Any, Any] = {}
        try:
            for t in texts:
                entry = ast.literal_eval(t)
                if not isinstance(entry, dict):
                    raise ValueError
                merged.update(entry)
            return str(merged)
        except (ValueError, SyntaxError):
            return "\n".join(texts)
    return "\n".join(_yaml_list_item(t) for t in texts)
