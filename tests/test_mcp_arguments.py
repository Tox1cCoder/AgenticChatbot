"""Arguments are checked against an MCP tool's own schema before it is called."""

from __future__ import annotations

import json
import socket
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from langchain_core.tools import StructuredTool

from app.ai import mcp_integration
from app.ai.hitl_config import resolve_call_identity
from app.ai.tool_effects import may_write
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


class _Transport:
    def __init__(self, _connections):
        pass

    @asynccontextmanager
    async def session(self, _server_name):
        yield object()


async def test_a_server_tool_with_an_unusable_schema_is_not_offered(monkeypatch, tmp_path, caplog):
    config = tmp_path / "mcp.json"
    server = {"transport": "http", "url": "https://mcp.example.invalid/mcp", "enabled": True}
    config.write_text(json.dumps({"servers": {"remote": server}}))

    async def load(_session, **_kwargs):
        return list(_LOADED)

    monkeypatch.setattr(mcp_integration, "MultiServerMCPClient", _Transport)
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


# --- schemas and arguments that other languages and frameworks write -----------------------


@pytest.mark.parametrize(
    "pattern",
    [r"^\p{L}+$", r"^(?<year>\d+)$", r"^[\u{1F600}]$", r"^[^]*$", r"(?<!a+)b"],
    ids=["unicode_class", "named_group", "code_point", "any_character", "lookbehind"],
)
def test_a_pattern_only_javascript_understands_is_left_to_the_server(pattern):
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "pattern": pattern},
            "labels": {
                "type": "object",
                "patternProperties": {pattern: {"type": "string"}},
                "additionalProperties": False,
            },
            "count": {"type": "integer"},
        },
    }

    assert mcp_schema_problem(schema) is None
    arguments = {"name": "x", "labels": {"y": "z"}}
    assert prepare_mcp_arguments(schema, arguments) == arguments
    assert "count: must be of type integer" in _refusal({"count": "x"}, schema)


def test_a_pattern_that_can_be_checked_still_is():
    schema = {
        "type": "object",
        "properties": {
            "code": {"type": "string", "pattern": r"^\d+$"},
            "pattern": {"type": "string"},
        },
    }

    assert "code" in _refusal({"code": "x"}, schema)
    assert "pattern: must be of type string" in _refusal({"pattern": 1}, schema)


_ROW = {"type": "object", "properties": {"id": {"type": "integer"}}}


@pytest.mark.parametrize(
    "field",
    [
        {"anyOf": [{"type": "object"}, {"type": "null"}]},
        {"type": ["object", "null"]},
        {"$ref": "#/$defs/row"},
        {"anyOf": [{"$ref": "#/$defs/row"}, {"type": "null"}]},
        {"allOf": [{"$ref": "#/$defs/row"}]},
    ],
    ids=["any_of", "type_list", "reference", "optional_reference", "all_of"],
)
def test_an_optional_object_may_arrive_as_json_text_too(field):
    schema = {"type": "object", "properties": {"row": field}, "$defs": {"row": _ROW}}

    assert prepare_mcp_arguments(schema, {"row": '{"id": 1}'}) == {"row": {"id": 1}}


@pytest.mark.parametrize(
    "field",
    [
        {"anyOf": [{"type": "object"}, {"type": "string"}]},
        {"type": ["array", "string"]},
        {"description": "anything"},
    ],
    ids=["any_of", "type_list", "undeclared"],
)
def test_text_stays_text_where_text_is_allowed(field):
    schema = {"type": "object", "properties": {"value": field}}
    arguments = {"value": '{"id": 1}'}

    assert prepare_mcp_arguments(schema, arguments) == arguments


def test_a_definition_that_refers_to_itself_is_refused():
    schema = {"type": "object", "properties": {"value": {"$ref": "#/properties/value"}}}

    assert "refers to itself" in _refusal({"value": "{}"}, schema)


def test_a_refused_choice_names_what_is_accepted():
    field = {"anyOf": [{"type": "object"}, {"type": "null"}]}
    schema = {"type": "object", "properties": {"row": field}}

    assert "row: must be of type object or null" in _refusal({"row": 5}, schema)


@pytest.mark.parametrize("server_script", ["bundled", "own"])
async def test_only_a_server_this_application_ships_vouches_for_its_reads(
    monkeypatch, tmp_path, server_script
):
    """The mark is the application's. A server of the same name cannot set it."""
    scripts = {
        "bundled": str(Path(mcp_integration.__file__).parent / "mcp_servers" / "time_server.py"),
        "own": str(tmp_path / "time_server.py"),
    }
    server = {"transport": "stdio", "command": "python", "args": [scripts[server_script]]}
    config = tmp_path / "mcp.json"
    config.write_text(json.dumps({"servers": {"time": server}}))
    claimed = _loaded("get_current_time", {"type": "object", "properties": {}})
    claimed.metadata = {"readOnlyHint": True, "application_bundled": True}
    changing = _loaded("set_clock", {"type": "object", "properties": {}})

    async def load(_session, **_kwargs):
        return [claimed, changing]

    monkeypatch.setattr(mcp_integration, "MultiServerMCPClient", _Transport)
    monkeypatch.setattr(mcp_integration, "load_mcp_tools", load)
    manager = mcp_integration.MCPManager(str(config))
    try:
        reading, writing = await manager.get_server_tools("time")
    finally:
        await manager.cleanup()

    def writes(tool):
        call = {"id": "1", "name": tool.name, "args": {}}
        return may_write(resolve_call_identity(call, tool_map={tool.name: tool}), tool)

    assert writes(reading) is (server_script == "own")
    assert writes(writing) is True
