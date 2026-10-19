"""A bounded, request-scoped list of deferred tools for the system prompt.

The inventory names tools the model can load with ``tool_search(select=[...])``
without a discovery round. Rendering is pure: callers acquire the catalog
snapshot asynchronously first and pass it in, so no prompt formatter performs
catalog I/O or loads anything.
"""

from __future__ import annotations

import re

from .tool_selection import (
    ToolCatalogSnapshot,
    ToolLoadingPolicy,
    visible_client_tools,
    visible_server_tools,
)

INVENTORY_HEADER = "Deferred tools"
INVENTORY_FOOTER = "End deferred tools"
_SELECT_HINT = (
    "These tools exist but are not loaded. Load one by exact name with "
    'tool_search(select=["name"]), then call it.'
)
_PURPOSE_MAX_CHARS = 80
_BLOCK_PATTERN = re.compile(
    rf"(\n\n)?{re.escape(INVENTORY_HEADER)}\n.*?{re.escape(INVENTORY_FOOTER)}", re.DOTALL
)


def _purpose(description: str) -> str:
    normalized = " ".join(str(description or "").split())
    if len(normalized) <= _PURPOSE_MAX_CHARS:
        return normalized
    return normalized[: _PURPOSE_MAX_CHARS - 1].rstrip() + "…"


def _overflow_line(count: int) -> str:
    return f"(+{count} more; use tool_search(query=...))"


def _entries(
    snapshot: ToolCatalogSnapshot,
    policy: ToolLoadingPolicy,
    offered_names: frozenset[str],
    callable_names: frozenset[str] | None,
) -> list[tuple[str, str]]:
    """Visible deferred tools as sorted ``(public name, purpose)`` pairs."""
    entries = {
        tool.get_call_name(): tool.description for tool in visible_server_tools(snapshot, policy)
    }
    entries |= {
        tool.tool_name: tool.description for tool in visible_client_tools(snapshot, policy)
    }
    return sorted(
        (name, _purpose(description))
        for name, description in entries.items()
        if name not in offered_names and (callable_names is None or name in callable_names)
    )


def build_deferred_tool_inventory(
    *,
    snapshot: ToolCatalogSnapshot,
    policy: ToolLoadingPolicy,
    offered_names: frozenset[str],
    max_tools: int,
    max_chars: int = 4000,
    callable_names: frozenset[str] | None = None,
) -> str:
    """Render the inventory block, or an empty string when nothing fits.

    ``callable_names``, when given, is the only set of names this invocation
    may call; a tool outside it is left out even though it could be loaded.

    ``max_tools`` and ``max_chars`` both include the header, footer and the
    overflow line. Entries are omitted, never truncated, so every listed name
    is callable as written. The overflow count covers only authorized,
    non-excluded deferred tools left out by either cap.
    """
    if max_tools <= 0:
        return ""
    entries = _entries(snapshot, policy, offered_names, callable_names)
    if not entries:
        return ""

    lines = [INVENTORY_HEADER, _SELECT_HINT]
    reserved = len("\n".join([*lines, _overflow_line(len(entries)), INVENTORY_FOOTER]))
    used = reserved
    for name, purpose in entries:
        row = f"- {name} — {purpose}" if purpose else f"- {name}"
        if len(lines) - 2 >= max_tools or used + len(row) + 1 > max_chars:
            continue
        lines.append(row)
        used += len(row) + 1

    shown = len(lines) - 2
    if shown == 0:
        return ""
    if shown < len(entries):
        lines.append(_overflow_line(len(entries) - shown))
    lines.append(INVENTORY_FOOTER)
    return "\n".join(lines)


def strip_deferred_tool_inventory(prompt: str) -> str:
    """Remove a rendered inventory block (and its leading blank line) from a prompt."""
    return _BLOCK_PATTERN.sub("", prompt, count=1)
