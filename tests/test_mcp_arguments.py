"""Arguments are checked against an MCP tool's own schema before it is called."""

from __future__ import annotations

import json
import socket
from contextlib import asynccontextmanager

import pytest
from langchain_core.tools import StructuredTool

from app.ai import mcp_integration
from app.core.mcp_adapter_utils import (
    InvalidToolArgumentsError,
    mcp_schema_problem,
    prepare_mcp_arguments,
    sanitize_mcp_schema,
)
from client_backend.services.local_mcp_manager import LocalMCPManager

_SCHEMA = {
    "type": "object",
    "properties": {
        "count": {"type": "integer"},
        "mode": {"type": "string", "enum": ["fast", "slow"]},
        "filters": {"type": "object", "properties": {"tag": {"type": "string"}}},
        "rows": {"type": "array", "items": {"$ref": "#/$defs/row"}},
    },
    "required": ["count"],
    "$defs": {"row": {"type": "object", "properties": {"id": {"type": "integer"}}}},
}


def _refusal(arguments, schema=_SCHEMA) -> str:
    with pytest.raises(InvalidToolArgumentsError) as refused:
        prepare_mcp_arguments(schema, arguments)
    return str(refused.value)


def test_arguments_that_fit_pass_unchanged():
    arguments = {"count": 2, "mode": "fast", "rows": [{"id": 1}]}

    assert prepare_mcp_arguments(_SCHEMA, arguments) == arguments


@pytest.mark.parametrize(
    ("arguments", "said"),
    [
        ({}, "count: is required"),
        ({"count": "many"}, "count: must be of type integer"),
        ({"count": 1, "mode": "medium"}, 'mode: must be one of "fast", "slow"'),
        ({"count": 1, "filters": {"tag": 5}}, "filters.tag: must be of type string"),
        ({"count": 1, "rows": [{"id": 1}, {"id": "x"}]}, "rows[1].id: must be of type integer"),
        ([1, 2], "arguments: must be of type object"),
    ],
)
def test_a_refusal_names_the_field_and_the_rule(arguments, said):
    assert said in _refusal(arguments)


def test_a_refusal_names_every_missing_field():
    refusal = _refusal({}, {**_SCHEMA, "required": ["count", "mode"]})

    assert "count: is required" in refusal
    assert "mode: is required" in refusal


def test_a_refusal_never_repeats_what_was_sent():
    refusal = _refusal({"count": "sk-live-SECRET", "mode": "sk-live-SECRET"})

    assert "SECRET" not in refusal


def test_a_refusal_never_repeats_a_field_name_the_schema_does_not_know():
    schema = {"type": "object", "patternProperties": {".*": {"type": "integer"}}}

    assert "SECRET" not in _refusal({"sk-live SECRET": "x"}, schema)


def test_a_refusal_is_bounded():
    schema = {
        "type": "object",
        "properties": {f"field_{n}": {"type": "integer"} for n in range(500)},
    }

    refusal = _refusal({f"field_{n}": "x" for n in range(500)}, schema)

    assert len(refusal) <= 600


@pytest.mark.parametrize("reference", ["https://example.invalid/row.json", "other.json#/row"])
def test_a_schema_elsewhere_is_refused_and_never_fetched(monkeypatch, reference):
    def no_network(*_args, **_kwargs):
        raise AssertionError("a schema reference reached the network")

    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    schema = {"type": "object", "properties": {"row": {"$ref": reference}}}

    assert mcp_schema_problem(schema)
    assert "schema" in _refusal({"row": {}}, schema)


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "properties": {"a": {"type": "no-such-type"}}},
        {"type": "object", "properties": {"a": {"$ref": "#/$defs/missing"}}},
        {"type": "object", "properties": "nothing"},
        {"$schema": "https://example.invalid/dialect", "type": "object"},
    ],
    ids=["unknown_type", "missing_definition", "not_a_schema", "unknown_dialect"],
)
def test_an_unusable_schema_is_refused(schema):
    assert mcp_schema_problem(schema)
    assert "schema" in _refusal({}, schema)


@pytest.mark.parametrize(
    "pair",
    [
        {"type": "array", "items": [{"type": "integer"}, {"type": "string"}]},
        {"type": "integer", "minimum": 0, "exclusiveMinimum": True},
    ],
    ids=["draft_7_tuple", "draft_4_bound"],
)
def test_a_schema_in_an_older_dialect_still_works(pair):
    """Sanitizing drops ``$schema``, so the dialect has to be told from the content."""
    schema = sanitize_mcp_schema(
        {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {"pair": pair},
        }
    )

    assert mcp_schema_problem(schema) is None


def test_an_object_sent_as_json_text_is_read():
    """Models send a parameter without declared fields as one string of JSON."""
    schema = {
        "type": "object",
        "properties": {"state": {"type": "object"}, "note": {"type": "string"}},
    }

    prepared = prepare_mcp_arguments(schema, {"state": '{"a": 1}', "note": '{"a": 1}'})

    assert prepared == {"state": {"a": 1}, "note": '{"a": 1}'}


def test_text_that_is_not_that_json_is_refused():
    schema = {"type": "object", "properties": {"state": {"type": "object"}}}

    assert "state: must be of type object" in _refusal({"state": "[1]"}, schema)
    assert "state: must be of type object" in _refusal({"state": '{"a": '}, schema)


# --- a tool whose schema cannot be used is not offered --------------------------


def _loaded(name: str, schema: dict) -> StructuredTool:
    async def run(**_arguments):
        return "done"

    return StructuredTool.from_function(
        coroutine=run, name=name, description=name, args_schema=schema, infer_schema=False
    )


_LOADED = [
    _loaded("look_up", {"type": "object", "properties": {}}),
    _loaded(
        "elsewhere",
        {"type": "object", "properties": {"row": {"$ref": "https://example.invalid/row.json"}}},
    ),
]


async def test_a_server_tool_with_an_unusable_schema_is_not_offered(monkeypatch, tmp_path, caplog):
    config = tmp_path / "mcp.json"
    server = {"transport": "http", "url": "https://mcp.example.invalid/mcp", "enabled": True}
    config.write_text(json.dumps({"servers": {"remote": server}}))

    class Transport:
        def __init__(self, _connections):
            pass

        @asynccontextmanager
        async def session(self, _server_name):
            yield object()

    async def load(_session):
        return list(_LOADED)

    monkeypatch.setattr(mcp_integration, "MultiServerMCPClient", Transport)
    monkeypatch.setattr(mcp_integration, "load_mcp_tools", load)
    manager = mcp_integration.MCPManager(str(config))
    try:
        offered = await manager.get_server_tools("remote")
    finally:
        await manager.cleanup()

    assert [tool.name for tool in offered] == ["look_up"]
    assert "remote::elsewhere" in caplog.text


def test_a_device_tool_with_an_unusable_schema_is_not_offered(caplog):
    records = LocalMCPManager._tool_records_from_loaded_tools("local", _LOADED)

    assert [record.name for record in records] == ["look_up"]
