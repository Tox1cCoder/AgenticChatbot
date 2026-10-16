"""Bounded prompt inventory of deferred tools."""

from __future__ import annotations

import pytest

from app.ai.client_tool_catalog import ClientToolDescriptor
from app.ai.deferred_tool_inventory import (
    INVENTORY_FOOTER,
    INVENTORY_HEADER,
    build_deferred_tool_inventory,
    strip_deferred_tool_inventory,
)
from app.ai.mcp_tool_catalog import ToolDescriptor
from app.ai.tool_selection import ToolCatalogSnapshot, ToolLoadingPolicy


def _server(name, description="Does a thing.", server="srv", call_name=None):
    tool = ToolDescriptor(name, server, description, [], [], f"fp-{name}")
    tool.call_name = call_name
    return tool


def _client(name, description="Client thing."):
    return ClientToolDescriptor(
        tool_name=name,
        server_name="dev",
        description=description,
        arg_names=[],
        required_arg_names=[],
        qualified_tool_id=f"dev::{name}",
        origin="client_mcp",
        device_id="device-1",
        session_id="sess-1",
        catalog_version=1,
        tool_instance_id=f"inst-{name}",
        source_tool_name=name.rsplit("__", 1)[-1],
    )


def _snapshot(server=(), client=()):
    return ToolCatalogSnapshot(tuple(server), tuple(client), 0, "sess-1", 1)


def _render(snapshot, *, policy=None, offered=(), max_tools=20, **kwargs):
    return build_deferred_tool_inventory(
        snapshot=snapshot,
        policy=policy or ToolLoadingPolicy(),
        offered_names=frozenset(offered),
        max_tools=max_tools,
        **kwargs,
    )


def _rows(text):
    return [line for line in text.splitlines() if " — " in line]


def test_inventory_is_empty_when_disabled():
    from app.ai.deferred_tool_inventory import build_deferred_tool_inventory
    from app.ai.tool_selection import ToolCatalogSnapshot, ToolLoadingPolicy

    result = build_deferred_tool_inventory(
        snapshot=ToolCatalogSnapshot((), (), 0, None, None),
        policy=ToolLoadingPolicy(), offered_names=frozenset(), max_tools=0,
    )
    assert result == ""


def test_an_empty_catalog_renders_nothing():
    assert _render(_snapshot()) == ""


def test_a_zero_cap_renders_nothing_even_with_tools():
    assert _render(_snapshot([_server("read_file")]), max_tools=0) == ""


def test_rows_are_sorted_by_public_name_with_header_select_hint_and_footer():
    snapshot = _snapshot(
        [_server("write_file"), _server("search", call_name="brave__search")],
        [_client("client__dev__open")],
    )

    text = _render(snapshot)

    assert text.startswith(INVENTORY_HEADER)
    assert text.rstrip().endswith(INVENTORY_FOOTER)
    assert "tool_search(select=" in text
    assert [row.split(" — ")[0].strip("- ") for row in _rows(text)] == [
        "brave__search",
        "client__dev__open",
        "write_file",
    ]


def test_seventy_tools_are_capped_with_an_accurate_overflow():
    snapshot = _snapshot([_server(f"tool_{index:02d}") for index in range(70)])

    text = _render(snapshot, max_tools=20)

    assert len(_rows(text)) == 20
    assert "(+50 more; use tool_search(query=...))" in text
    assert len(text) <= 4000


def test_purposes_are_normalized_and_capped_at_eighty_characters():
    long = "Reads\nfiles   from\tdisk. " + "x" * 200
    text = _render(_snapshot([_server("read_file", long)]))

    [row] = _rows(text)
    purpose = row.split(" — ", 1)[1]
    assert "\n" not in purpose and "  " not in purpose
    assert len(purpose) <= 80
    assert purpose.startswith("Reads files from disk.")


def test_the_total_budget_covers_header_footer_and_overflow():
    snapshot = _snapshot([_server(f"tool_{index:03d}", "y" * 120) for index in range(200)])

    text = _render(snapshot, max_tools=200, max_chars=1000)

    assert len(text) <= 1000
    rows = _rows(text)
    assert rows
    assert f"(+{200 - len(rows)} more; use tool_search(query=...))" in text


def test_a_name_too_long_for_the_budget_is_omitted_not_truncated():
    long_name = "n" * 300
    snapshot = _snapshot([_server("a_tool"), _server(long_name)])

    text = _render(snapshot, max_chars=400)

    assert long_name not in text
    assert "n" * 50 not in text
    assert [row.split(" — ")[0].strip("- ") for row in _rows(text)] == ["a_tool"]
    assert "(+1 more; use tool_search(query=...))" in text


def test_nothing_renders_when_no_entry_fits():
    assert _render(_snapshot([_server("n" * 300)]), max_chars=200) == ""


def test_already_offered_tools_are_not_repeated():
    snapshot = _snapshot([_server("read_file"), _server("write_file")])

    text = _render(snapshot, offered={"read_file"})

    assert "read_file" not in text
    assert "write_file" in text


def test_forbidden_and_excluded_tools_are_never_listed_or_counted():
    snapshot = _snapshot(
        [_server("read_file"), _server("tavily_search"), _server("secret_tool", server="hidden")],
        [_client("client__dev__open")],
    )
    policy = ToolLoadingPolicy(server_allowlist=("srv",), client_allowlist=())

    text = _render(snapshot, policy=policy, max_tools=1)

    assert "tavily_search" not in text
    assert "secret_tool" not in text
    assert "client__dev__open" not in text
    assert "more;" not in text
    assert [row.split(" — ")[0].strip("- ") for row in _rows(text)] == ["read_file"]


@pytest.mark.parametrize("prefix", ["", "Some prompt text."])
def test_strip_removes_exactly_the_rendered_block(prefix):
    block = _render(_snapshot([_server("read_file")]))
    prompt = f"{prefix}{block}\n\nAfter."

    stripped = strip_deferred_tool_inventory(prompt)

    assert INVENTORY_HEADER not in stripped
    assert stripped == f"{prefix}\n\nAfter."
    assert strip_deferred_tool_inventory("no block here") == "no block here"
