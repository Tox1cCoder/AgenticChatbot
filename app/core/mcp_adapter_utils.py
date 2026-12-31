"""Shared MCP adapter normalization helpers for server and client managers."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Awaitable, Callable, Iterable, Iterator
from copy import copy
from functools import lru_cache
from itertools import islice
from typing import Any
from uuid import uuid4

from jsonschema import Draft4Validator, Draft7Validator, Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from jsonschema.validators import validator_for
from langchain_mcp_adapters.interceptors import MCPToolCallRequest, MCPToolCallResult
from mcp.types import CallToolResult
from pydantic import BaseModel as PydanticBaseModel
from pydantic import ValidationError as InputValidationError
from referencing import Registry
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012

logger = logging.getLogger(__name__)


class FailedToolContent(list[Any]):
    """The content of an MCP result that its server flagged ``isError``.

    The adapter turns such a result into plain content blocks, which read like any
    other answer. The type is what still says that the tool failed.
    """


def failed_text(message: str) -> FailedToolContent:
    """What a tool returns to say in plain words that it did not do what was asked."""
    return FailedToolContent([{"type": "text", "text": message}])


def mcp_result_failed(result: Any) -> bool:
    """Whether the MCP server reported a failure in its flag or typed result."""
    if isinstance(result, FailedToolContent):
        return True
    if not isinstance(result, dict):
        return False
    typed = result.get("structuredContent")
    return result.get("isError") is True or (
        isinstance(typed, dict) and typed.get("result_status") == "error"
    )


class InvalidToolResultError(RuntimeError):
    """A result that breaks the output schema of the tool that gave it.

    The tool ran, so whether it changed something is not known.
    """

    def __init__(self) -> None:
        super().__init__(
            "The tool ran, but its result does not match the output schema it declares"
        )


#: How the MCP SDK says that a result fails its schema. It raises a plain
#: ``RuntimeError`` whose text goes on to quote the result.
_REFUSED_RESULT = re.compile(
    r"Invalid structured content returned by tool |Invalid schema for tool "
    r"|Tool .* has an output schema but did not return structured content"
)


class _ReportedMCPError(dict[str, Any]):
    """Typed details the MCP server returned with its failure flag."""


async def preserve_mcp_error_details(
    request: MCPToolCallRequest,
    handler: Callable[[MCPToolCallRequest], Awaitable[MCPToolCallResult]],
) -> MCPToolCallResult:
    result = await handler(request)
    if (
        isinstance(result, CallToolResult)
        and result.isError
        and result.structuredContent is not None
    ):
        # The adapter throws away the artifact on its error path. Let it convert
        # the content blocks, and carry the failure flag in the in-process artifact.
        return result.model_copy(
            update={
                "isError": False,
                "structuredContent": _ReportedMCPError(result.structuredContent),
            }
        )
    return result


async def call_mcp_tool(tool: Any, arguments: dict[str, Any]) -> Any:
    """Run a tool the MCP adapter loaded and return all that its server answered.

    Only a call made as a ``ToolCall`` returns the artifact, which holds the typed
    half of the answer, and says whether the server flagged a failure.
    """
    call = {"type": "tool_call", "id": uuid4().hex, "name": tool.name, "args": arguments}
    try:
        answer = await tool.ainvoke(call)
    except RuntimeError as exc:
        if _REFUSED_RESULT.match(str(exc)):
            raise InvalidToolResultError from None
        raise
    if answer.status == "error":
        content = answer.content
        return failed_text(content) if isinstance(content, str) else FailedToolContent(content)
    typed = (answer.artifact or {}).get("structured_content")
    if isinstance(typed, _ReportedMCPError):
        return {"content": answer.content, "structuredContent": dict(typed), "isError": True}
    if typed is None:
        return answer.content
    return {"content": answer.content, "structuredContent": typed}


class InvalidToolArgumentsError(ValueError):
    """Arguments a tool's own schema refuses, so the tool was not called.

    The message names fields and rules, never a value: it goes to the model, to
    the trace and to API clients.
    """

    rejected_before_effect = True


#: Tried in order for a schema that does not name its dialect.
#: :func:`sanitize_mcp_schema` drops the name, because models refuse it.
_DIALECTS = (Draft202012Validator, Draft7Validator, Draft4Validator)
_MAX_REPORTED_PROBLEMS = 5
_MAX_PROBLEM_CHARS = 500
#: Keywords whose value is data, where ``$ref`` is not a reference.
_DATA_KEYWORDS = frozenset({"const", "default", "enum", "example", "examples"})
_JSON_CONTAINERS = {"object": dict, "array": list}
_MAX_REFERENCE_DEPTH = 20


def invalid_input(refused: InputValidationError) -> InvalidToolArgumentsError:
    """The same refusal, for a tool whose input is a Pydantic model."""
    problems = []
    for error in refused.errors(include_input=False, include_url=False, include_context=False):
        field = ".".join(str(part) for part in error["loc"])
        rule = error["msg"].removeprefix("Value error, ")
        problems.append((f"{field}: {rule}" if field else rule)[:_MAX_PROBLEM_CHARS])
    return InvalidToolArgumentsError("; ".join(problems[:_MAX_REPORTED_PROBLEMS]))


def mcp_schema_problem(schema: dict[str, Any]) -> str | None:
    """Why arguments cannot be checked against ``schema``; ``None`` when they can."""
    checked = _validator(json.dumps(schema, default=str))
    return checked if isinstance(checked, str) else None


def has_usable_schema(qualified_id: str, schema: dict[str, Any]) -> bool:
    """Whether a tool just loaded may be offered; logs why when it may not."""
    problem = mcp_schema_problem(schema)
    if problem is None:
        return True
    logger.warning("MCP tool '%s' is not offered. Its schema: %s", qualified_id, problem)
    return False


def prepare_mcp_arguments(schema: dict[str, Any], arguments: Any) -> dict[str, Any]:
    """The arguments to send, or :class:`InvalidToolArgumentsError`.

    A field declared as an object or array may arrive as its JSON text. Models
    send that for a parameter whose fields are not declared.
    """
    validator = _validator(json.dumps(schema, default=str))
    if isinstance(validator, str):
        raise InvalidToolArgumentsError(f"The tool's own schema cannot be used: {validator}")
    if isinstance(arguments, dict):
        arguments = _with_json_text_read(schema, arguments)
    try:
        problems = [
            _describe(error)
            for error in islice(validator.iter_errors(arguments), _MAX_REPORTED_PROBLEMS)
        ]
    except RecursionError:
        raise InvalidToolArgumentsError(
            "The tool's own schema cannot be used: it refers to itself without end"
        ) from None
    if problems:
        text = "; ".join(dict.fromkeys(problems))
        if len(text) > _MAX_PROBLEM_CHARS:
            text = f"{text[:_MAX_PROBLEM_CHARS]}..."
        raise InvalidToolArgumentsError(f"Invalid arguments: {text}")
    return arguments


@lru_cache(maxsize=1024)
def _validator(schema_json: str) -> Any:
    """A validator for the schema, or the reason why there is none."""
    schema = _without_foreign_patterns(json.loads(schema_json))
    if "$schema" in schema:
        named = validator_for(schema, default=None)
        if named is None:
            return "it names an unknown JSON Schema dialect"
        dialects = (named,)
    else:
        dialects = _DIALECTS
    usable = next((dialect for dialect in dialects if _accepts(dialect, schema)), None)
    if usable is None:
        return "it is not a valid JSON Schema"

    # An empty registry never fetches: only references inside the schema resolve.
    registry: Registry = Registry()
    resolver = registry.resolver_with_root(DRAFT202012.create_resource(schema))
    for reference in _references(schema):
        try:
            resolver.lookup(reference)
        except Unresolvable:
            return "it refers to a definition it does not contain"
    return usable(schema, registry=registry)


def _without_foreign_patterns(node: Any) -> Any:
    """The schema without the patterns Python cannot read, which its server still checks.

    JSON Schema patterns are JavaScript's. One that uses more than Python knows is no
    reason to hide the whole tool.
    """
    if isinstance(node, list):
        return [_without_foreign_patterns(item) for item in node]
    if not isinstance(node, dict):
        return node
    kept = {
        key: _without_foreign_patterns(value)
        if key not in _DATA_KEYWORDS or isinstance(value, dict)
        else value
        for key, value in node.items()
        if key != "pattern" or not isinstance(value, str) or _is_python_pattern(value)
    }
    named = kept.get("patternProperties")
    if isinstance(named, dict):
        readable = {name: rule for name, rule in named.items() if _is_python_pattern(name)}
        if len(readable) < len(named):
            # Which names the lost patterns allow is unknown, so no name is "additional".
            kept["patternProperties"] = readable
            kept.pop("additionalProperties", None)
    return kept


def _is_python_pattern(pattern: str) -> bool:
    try:
        re.compile(pattern)
    except re.error:
        return False
    return True


def _accepts(dialect: Any, schema: dict[str, Any]) -> bool:
    try:
        dialect.check_schema(schema)
    except SchemaError:
        return False
    return True


def _references(node: Any) -> Iterator[str]:
    if isinstance(node, list):
        for item in node:
            yield from _references(item)
    elif isinstance(node, dict):
        for key, value in node.items():
            if key == "$ref" and isinstance(value, str):
                yield value
            elif key not in _DATA_KEYWORDS or isinstance(value, dict):
                yield from _references(value)


def _with_json_text_read(schema: dict[str, Any], arguments: dict[str, Any]) -> dict[str, Any]:
    declared = schema.get("properties")
    if not isinstance(declared, dict):
        return arguments
    read: dict[str, Any] = {}
    for name, value in arguments.items():
        if not isinstance(value, str):
            continue
        types = _accepted_types(declared.get(name), schema)
        wanted = tuple(kind for each, kind in _JSON_CONTAINERS.items() if each in types)
        if not wanted or "string" in types:
            continue
        try:
            parsed = json.loads(value)
        except ValueError:
            continue
        if isinstance(parsed, wanted):
            read[name] = parsed
    return {**arguments, **read}


def _accepted_types(field: Any, root: dict[str, Any], depth: int = 0) -> frozenset[str]:
    """The types a field takes. One that does not say takes text, like any other value."""
    unknown = frozenset({"string"})
    if not isinstance(field, dict) or depth > _MAX_REFERENCE_DEPTH:
        return unknown
    if (declared := field.get("type")) is not None:
        return frozenset(declared if isinstance(declared, list) else [str(declared)])
    if isinstance(reference := field.get("$ref"), str):
        return _accepted_types(_definition(reference, root), root, depth + 1)
    if isinstance(choices := field.get("anyOf") or field.get("oneOf"), list):
        return frozenset().union(*(_accepted_types(each, root, depth + 1) for each in choices))
    if isinstance(parts := field.get("allOf"), list) and parts:
        return frozenset.intersection(*(_accepted_types(each, root, depth + 1) for each in parts))
    return unknown


def _definition(reference: str, root: dict[str, Any]) -> Any:
    node: Any = root
    for part in reference.removeprefix("#").split("/")[1:]:
        node = node.get(part) if isinstance(node, dict) else None
    return node


def _describe(error: ValidationError) -> str:
    """One problem as ``field: rule``, without the value or an unknown field name."""
    # Only names the schema declares are known to be the schema's and not the sender's.
    declared = {part for part in error.absolute_schema_path if isinstance(part, str)}
    path = ""
    for part in error.absolute_path:
        if isinstance(part, int):
            path += f"[{part}]"
        else:
            path += f"{'.' if path else ''}{part if part in declared else '?'}"

    rule = error.validator_value
    if error.validator == "required":
        # One error per missing field; only its message says which one.
        missing = next((name for name in rule if error.message.startswith(repr(name))), "a field")
        return f"{path}{'.' if path else ''}{missing}: is required"
    if error.validator == "type":
        wanted = " or ".join(rule) if isinstance(rule, list) else rule
        reason = f"must be of type {wanted}"
    elif error.validator in {"anyOf", "oneOf"} and (
        choices := [each.validator_value for each in error.context if each.validator == "type"]
    ):
        names = [name for each in choices for name in (each if isinstance(each, list) else [each])]
        reason = f"must be of type {' or '.join(dict.fromkeys(names))}"
    elif error.validator == "enum":
        reason = f"must be one of {', '.join(json.dumps(item, default=str) for item in rule)}"
    else:
        reason = f"breaks the schema rule '{error.validator}'"
    return f"{path or 'arguments'}: {reason}"


def default_mcp_input_schema() -> dict[str, Any]:
    """Return the normalized empty input schema used for tools without arguments."""

    return {"type": "object", "properties": {}}


def normalize_mcp_transport(value: Any) -> str:
    """Normalize transport aliases into the names expected by MCP adapters."""

    transport = str(value or "stdio").strip().lower()
    if transport == "http":
        return "streamable_http"
    return transport


def build_mcp_server_entry(
    *,
    transport: Any,
    command: str | None = None,
    args: list[str] | None = None,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    url: str | None = None,
    headers: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Build one MultiServerMCPClient server entry from normalized config fields."""

    normalized_transport = normalize_mcp_transport(transport)

    if normalized_transport == "stdio":
        if not command:
            return None

        entry: dict[str, Any] = {
            "transport": "stdio",
            "command": command,
            "args": list(args or []),
        }
        if cwd:
            entry["cwd"] = cwd
        if env:
            entry["env"] = env
        return entry

    if normalized_transport in {"streamable_http", "sse"}:
        if not url:
            return None

        entry = {
            "transport": normalized_transport,
            "url": url,
        }
        if headers:
            entry["headers"] = headers
        return entry

    return None


_REDUNDANT_MCP_TOOL_PREFIXES = frozenset({"default_api"})


def _normalize_name_prefix(value: str | None) -> str:
    return str(value or "").strip().lower()


def clean_mcp_tool_name(
    tool_name: str,
    *,
    server_name: str | None = None,
    redundant_prefixes: Iterable[str] | None = None,
) -> str:
    """
    Remove known adapter-added MCP tool prefixes without stripping arbitrary names.

    Some adapters surface tools as ``default_api:tool_name`` or ``server_alias:tool_name``
    even though the prefix is redundant in this application because server ownership is
    tracked separately. Arbitrary ``prefix:tool`` values are preserved to avoid corrupting
    semantic tool names that legitimately contain a colon.
    """

    raw_name = str(tool_name or "")
    if ":" not in raw_name:
        return raw_name

    prefix, remainder = raw_name.split(":", 1)
    normalized_prefix = _normalize_name_prefix(prefix)
    if not remainder:
        return raw_name

    allowed_prefixes = {
        _normalize_name_prefix(value)
        for value in (redundant_prefixes or _REDUNDANT_MCP_TOOL_PREFIXES)
        if str(value or "").strip()
    }
    if server_name:
        allowed_prefixes.add(_normalize_name_prefix(server_name))

    if normalized_prefix in allowed_prefixes:
        return remainder

    return raw_name


def _filter_mcp_schema_recursively(schema: Any) -> Any:
    unsupported_keys = {"$schema", "additionalProperties"}

    if isinstance(schema, dict):
        filtered: dict[str, Any] = {}
        for key, value in schema.items():
            if key in unsupported_keys or value is None:
                continue

            if key in {"properties", "items", "anyOf", "allOf", "oneOf", "definitions"}:
                filtered_value = _filter_mcp_schema_recursively(value)
                if filtered_value:
                    filtered[key] = filtered_value
                continue

            if isinstance(value, dict):
                filtered_value = _filter_mcp_schema_recursively(value)
                if filtered_value:
                    filtered[key] = filtered_value
                continue

            if isinstance(value, list):
                filtered[key] = [
                    _filter_mcp_schema_recursively(item) for item in value if item is not None
                ]
                continue

            filtered[key] = value

        if filtered.get("type") == "array" and "items" not in filtered:
            filtered["items"] = {"type": "string"}

        return filtered

    if isinstance(schema, list):
        return [_filter_mcp_schema_recursively(item) for item in schema if item is not None]

    return schema


def _remove_non_string_enums(schema: Any) -> Any:
    if isinstance(schema, dict):
        cleaned: dict[str, Any] = {}
        for key, value in schema.items():
            if (
                key == "enum"
                and isinstance(value, list)
                and any(not isinstance(item, str) for item in value)
            ):
                continue
            cleaned[key] = _remove_non_string_enums(value)
        return cleaned

    if isinstance(schema, list):
        return [_remove_non_string_enums(item) for item in schema]

    return schema


def _normalize_schema_dict(schema: dict[str, Any]) -> dict[str, Any]:
    filtered = _filter_mcp_schema_recursively(schema)
    filtered = _remove_non_string_enums(filtered)
    if not filtered.get("properties"):
        filtered["properties"] = {}
    if not filtered.get("type"):
        filtered["type"] = "object"
    return filtered


def sanitize_mcp_schema(schema: Any) -> dict[str, Any]:
    """Export one schema value into a sanitized JSON-schema dict without mutation."""

    if not schema:
        return default_mcp_input_schema()

    if isinstance(schema, dict):
        return _normalize_schema_dict(schema)

    exported_schema: Any = None

    if (
        isinstance(schema, type)
        and issubclass(schema, PydanticBaseModel)
        or isinstance(schema, PydanticBaseModel)
    ):
        exported_schema = schema.model_json_schema()

    if not exported_schema:
        for attr_name in ("model_json_schema", "json_schema", "schema"):
            exporter = getattr(schema, attr_name, None)
            if not callable(exporter):
                continue
            try:
                exported_schema = exporter()
                break
            except TypeError:
                try:
                    exported_schema = exporter(by_alias=True)
                    break
                except Exception:
                    continue
            except Exception:
                continue

    if isinstance(exported_schema, dict):
        return _normalize_schema_dict(exported_schema)

    return default_mcp_input_schema()


def clone_mcp_tool(tool: Any, *, server_name: str | None = None, bundled: bool = False) -> Any:
    """Clone one MCP tool with a normalized name and sanitized args schema.

    ``bundled`` says that the server is one this application ships, so what the tool
    says about itself is the application's own word.
    """

    cloned_tool = tool.model_copy(deep=False) if hasattr(tool, "model_copy") else copy(tool)
    cloned_tool.name = clean_mcp_tool_name(
        str(getattr(tool, "name", "") or "unknown"),
        server_name=server_name,
    )
    cloned_tool.args_schema = sanitize_mcp_schema(getattr(tool, "args_schema", None))
    if server_name:
        metadata = dict(getattr(cloned_tool, "metadata", {}) or {})
        # Application-owned identity: overwrite rather than setdefault() so a
        # remote MCP server cannot forge tool_origin/server_name/qualified_tool_id
        # via metadata it controls (see "Canonical Tool Identity" contract).
        metadata["tool_origin"] = "server_mcp"
        metadata["server_name"] = server_name
        metadata["source_tool_name"] = cloned_tool.name
        metadata["qualified_tool_id"] = f"{server_name}::{cloned_tool.name}"
        metadata["application_bundled"] = bundled
        cloned_tool.metadata = metadata
    return cloned_tool
