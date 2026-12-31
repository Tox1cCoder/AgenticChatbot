"""Device-scoped MCP configuration and execution endpoints."""

from __future__ import annotations

import hashlib
import json
import shlex
import sys
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED
from pydantic import ValidationError

from app.core.mcp_adapter_utils import (
    FailedToolContent,
    InvalidToolArgumentsError,
    prepare_mcp_arguments,
)
from app.schemas.runtime_protocol import (
    DEFAULT_MAX_RESULT_MEDIA_BYTES,
    DEFAULT_MAX_RESULT_TEXT_BYTES,
    RUNTIME_ERROR_SENSITIVE_PATH,
    RUNTIME_ERROR_TOOL_CONNECTION_LOST,
)
from client_backend.api.common import make_api_response
from client_backend.core.auth import require_local_session
from client_backend.core.config import client_settings
from client_backend.core.logging import get_logger
from client_backend.core.security import LocalSessionPayload
from client_backend.schemas.mcp_config import MCPProfileScope, MCPToolExecuteRequest
from client_backend.services.desktop_commander_policy import SensitivePathError
from client_backend.services.local_mcp_manager import (
    LocalMCPManager,
    get_mcp_manager,
    shutdown_mcp_manager,
)
from client_backend.services.mcp_config_migration import prepare_mcp_config_store
from client_backend.services.mcp_config_store import (
    EffectiveMCPServer,
    MCPConfigConflictError,
    MCPConfigStore,
)
from client_backend.services.runtime_bridge import get_runtime_bridge
from client_backend.services.sandbox import launch as sandbox_launch
from client_backend.services.sandbox.mode import read_sandbox_mode, write_sandbox_mode
from client_backend.services.server_api import AuthenticationError
from shared.runtime_results import cap_tool_result

logger = get_logger(__name__)


def _catalog_version(tools: list[dict[str, Any]]) -> str:
    """Deterministic ``sha256:<hex>`` content hash of sidecar tool descriptors.

    Order-independent (sorted by serverName+name with canonical arg schemas) so the
    value can be compared across processes, mirroring the canonical server's
    ``compute_catalog_version``.
    """
    canonical = sorted(
        (
            str(t.get("serverName") or ""),
            str(t.get("name") or ""),
            json.dumps(t.get("argsSchema") or {}, sort_keys=True, default=str),
        )
        for t in tools
    )
    digest = hashlib.sha256(json.dumps(canonical, sort_keys=True).encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


router = APIRouter(prefix="/mcp", tags=["mcp"])


def _scope(session: LocalSessionPayload) -> MCPProfileScope:
    return MCPProfileScope(
        user_id=session.user_id,
        device_identifier=session.device_identifier,
    )


def _store(session: LocalSessionPayload) -> MCPConfigStore:
    store, _ = prepare_mcp_config_store(_scope(session))
    return store


async def _reload_manager(scope: MCPProfileScope) -> LocalMCPManager:
    await shutdown_mcp_manager(scope)
    manager = get_mcp_manager(scope)
    await manager.initialize()
    return manager


async def _refresh_runtime_bridge_catalogs_if_connected(
    scope: MCPProfileScope,
) -> None:
    bridge = get_runtime_bridge()
    if not bridge.is_connected() or not bridge.get_registered_device_id():
        return
    if bridge.get_device_identifier() != scope.device_identifier:
        return
    bridge_scope = getattr(bridge, "_mcp_scope", None)
    if bridge_scope is not None and bridge_scope != scope:
        return
    try:
        await bridge.refresh_catalogs()
    except AuthenticationError as exc:
        if exc.status_code != status.HTTP_403_FORBIDDEN:
            raise
        # The server can forget an idle runtime session while its WebSocket is
        # still open (for example after a runtime-store restart). A fresh
        # registration and handshake rebind both catalogs to a live session.
        await bridge.stop()
        if not await bridge.start(wait_for_connection=True):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Device runtime did not reconnect after its session expired",
            ) from exc


def _require_known_server(manager: LocalMCPManager, server_name: str) -> None:
    """404 an unknown/disabled server, matching the canonical contract.

    ``LocalMCPManager.servers`` holds exactly the enabled servers for this
    device scope, so a name absent from it is either unknown or disabled — the
    canonical route collapses both to 404 (``ServerNotFoundError``). Without
    this, an unknown server answered 200 with an empty list and a client could
    not tell it apart from a known server exposing zero tools (FR-MCP-005).
    """
    if server_name not in getattr(manager, "servers", {}):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"MCP server '{server_name}' not found",
        )


def _tool_payload(tool: Any) -> dict[str, Any]:
    return {
        "name": tool.name,
        "description": tool.description,
        "argsSchema": tool.input_schema,
        "serverName": tool.server_name,
        "qualifiedId": tool.qualified_id,
        "readOnly": tool.read_only,
        "trustedRead": tool.read_only and tool.qualified_id in client_settings.trusted_read_tools,
    }


def _manager_tool_lookup(manager: LocalMCPManager) -> dict[str, list[dict[str, Any]]]:
    lookup: dict[str, list[dict[str, Any]]] = {}
    for tool in manager.get_all_tools():
        lookup.setdefault(tool.name, []).append(_tool_payload(tool))
    return lookup


def _resolve_manager_tool(
    manager: LocalMCPManager,
    tool_name: str,
    *,
    server_name: str | None = None,
    qualified_tool_id: str | None = None,
) -> dict[str, Any] | None:
    """Resolve one device-local tool, refusing to guess between servers.

    Duplicate bare names across servers are legal, so an unqualified request
    matching more than one server raises 409 instead of silently taking the
    first indexed match (FR-CAP-010; parity with the canonical
    ``MCPManager.get_tool_by_name``).
    """
    matches = _manager_tool_lookup(manager).get(tool_name) or []
    normalized_id = str(qualified_tool_id or "").strip()
    normalized_server = str(server_name or "").strip()
    if normalized_id:
        return next(
            (
                tool
                for tool in matches
                if tool["qualifiedId"] == normalized_id
                and (not normalized_server or tool["serverName"] == normalized_server)
            ),
            None,
        )
    if normalized_server:
        return next(
            (tool for tool in matches if tool["serverName"] == normalized_server),
            None,
        )
    if not matches:
        return None
    owners = sorted({tool["serverName"] for tool in matches})
    if len(owners) > 1:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"MCP tool '{tool_name}' is provided by multiple servers "
                f"({', '.join(owners)}); specify serverName to disambiguate"
            ),
        )
    return matches[0]


def _server_info(
    server: EffectiveMCPServer,
    manager: LocalMCPManager,
) -> dict[str, Any]:
    runtime = manager.servers.get(server.name)
    tool_count = len(runtime.tools) if runtime and runtime.is_running() else 0
    config: dict[str, Any] = {
        "transport": server.transport,
        "enabled": server.enabled,
        "description": server.description,
    }
    if server.transport == "stdio":
        config.update(
            {
                "command": server.command,
                "args": server.args,
                "cwd": server.cwd,
                "envKeys": sorted(server.env),
            }
        )
    else:
        config.update(
            {
                "url": server.url,
                "headerKeys": sorted(server.headers),
            }
        )
    return {
        "name": server.name,
        "source": server.source,
        "transport": server.transport,
        "enabled": server.enabled,
        "description": server.description,
        "toolCount": tool_count,
        # Surface why an enabled server has no tools: a sandbox that could not be
        # prepared, or a start failure, is held in the runtime's error_message.
        # Without this the client can only show "enabled, 0 tools" and no reason.
        "running": bool(runtime and runtime.is_running()),
        "error": runtime.error_message if runtime else None,
        "config": config,
    }


def _custom_definition(
    payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
    transport = str(payload.get("transport") or "stdio").strip().lower()
    if transport == "http":
        transport = "streamable_http"
    env = {str(key): str(value) for key, value in (payload.get("env") or {}).items()}
    headers = {str(key): str(value) for key, value in (payload.get("headers") or {}).items()}
    common = {
        "transport": transport,
        "enabled": bool(payload.get("enabled", True)),
        "description": str(payload.get("description") or ""),
    }
    if transport == "stdio":
        definition = {
            **common,
            "command": payload.get("command"),
            "args": list(payload.get("args") or []),
            "cwd": payload.get("cwd"),
            "envKeys": sorted(env),
        }
    else:
        definition = {
            **common,
            "url": payload.get("url"),
            "headerKeys": sorted(headers),
        }
    return definition, env, headers


def _parse_server_url_payload(payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    raw_value = str(payload.get("url") or "").strip()
    if not raw_value:
        raise HTTPException(status_code=422, detail="`url` is required")

    name = str(payload.get("name") or "").strip()
    common = {
        "enabled": bool(payload.get("enabled", True)),
        "description": str(payload.get("description") or ""),
    }
    if raw_value.startswith(("http://", "https://")):
        return name or Path(raw_value.rstrip("/")).name or "mcp-server", {
            **common,
            "transport": "streamable_http",
            "url": raw_value,
        }

    parts = shlex.split(raw_value, posix=sys.platform != "win32")
    if not parts:
        raise HTTPException(status_code=422, detail="Unable to parse MCP command string")
    command, *args = parts
    return name or Path(command).stem or "mcp-server", {
        **common,
        "transport": "stdio",
        "command": command,
        "args": args,
    }


async def _save_custom(
    session: LocalSessionPayload,
    name: str,
    payload: dict[str, Any],
) -> None:
    store = _store(session)
    definition, env, headers = _custom_definition(payload)
    existing_credentials = store.secret_store.get_for_server(name)
    if "env" not in payload:
        env = existing_credentials.env
    if "headers" not in payload:
        headers = existing_credentials.headers
    try:
        store.save_custom_server(
            name,
            definition,
            env=env,
            headers=headers,
        )
    except MCPConfigConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc
    scope = _scope(session)
    await _reload_manager(scope)
    await _refresh_runtime_bridge_catalogs_if_connected(scope)


@router.get("/servers")
async def list_mcp_servers(
    session: LocalSessionPayload = Depends(require_local_session),
):
    store = _store(session)
    manager = get_mcp_manager(_scope(session))
    await manager.initialize()
    servers = [
        _server_info(server, manager)
        for server in sorted(store.list_effective_servers(), key=lambda item: item.name)
    ]
    return make_api_response(
        success=True,
        message="MCP servers retrieved successfully",
        data={
            "servers": servers,
            "totalCount": len(servers),
            "enabledCount": sum(1 for server in servers if server["enabled"]),
        },
    )


@router.get("/servers/{server_name}")
async def get_mcp_server(
    server_name: str,
    session: LocalSessionPayload = Depends(require_local_session),
):
    store = _store(session)
    manager = get_mcp_manager(_scope(session))
    await manager.initialize()
    server = next(
        (
            candidate
            for candidate in store.list_effective_servers()
            if candidate.name == server_name
        ),
        None,
    )
    if server is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="MCP server not found",
        )
    return make_api_response(
        success=True,
        message=f"Server '{server_name}' details retrieved successfully",
        data=_server_info(server, manager),
    )


@router.post("/servers", status_code=status.HTTP_201_CREATED)
async def add_mcp_server(
    payload: dict[str, Any],
    session: LocalSessionPayload = Depends(require_local_session),
):
    name = str(payload.get("name") or "").strip()
    if not name:
        raise HTTPException(status_code=422, detail="`name` is required")
    await _save_custom(session, name, payload)
    message = f"MCP server '{name}' saved successfully"
    return make_api_response(
        success=True,
        message=message,
        data={"message": message},
        status_code=status.HTTP_201_CREATED,
    )


@router.post("/servers/from-url", status_code=status.HTTP_201_CREATED)
async def add_mcp_server_from_url(
    payload: dict[str, Any],
    session: LocalSessionPayload = Depends(require_local_session),
):
    name, definition = _parse_server_url_payload(payload)
    await _save_custom(session, name, definition)
    message = f"MCP server '{name}' saved successfully"
    return make_api_response(
        success=True,
        message=message,
        data={"message": message},
        status_code=status.HTTP_201_CREATED,
    )


@router.delete("/servers/{server_name}")
async def remove_mcp_server(
    server_name: str,
    session: LocalSessionPayload = Depends(require_local_session),
):
    store = _store(session)
    try:
        action = store.delete_server(server_name)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="MCP server not found",
        ) from exc
    scope = _scope(session)
    await _reload_manager(scope)
    await _refresh_runtime_bridge_catalogs_if_connected(scope)
    message = (
        f"MCP server '{server_name}' disabled successfully"
        if action == "disabled_bundled"
        else f"MCP server '{server_name}' removed successfully"
    )
    return make_api_response(success=True, message=message, data={"message": message})


@router.patch("/servers/{server_name}/toggle")
async def toggle_mcp_server(
    server_name: str,
    enabled: bool = Query(..., description="True to enable, False to disable"),
    session: LocalSessionPayload = Depends(require_local_session),
):
    store = _store(session)
    try:
        store.set_enabled(server_name, enabled)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="MCP server not found",
        ) from exc
    scope = _scope(session)
    await _reload_manager(scope)
    await _refresh_runtime_bridge_catalogs_if_connected(scope)
    state = "enabled" if enabled else "disabled"
    message = f"MCP server '{server_name}' {state} successfully"
    return make_api_response(success=True, message=message, data={"message": message})


def _sandbox_state() -> dict[str, Any]:
    return {"mode": read_sandbox_mode(), "accountReady": sandbox_launch.sandbox_is_set_up()}


@router.get("/sandbox")
async def get_sandbox_mode_endpoint(
    session: LocalSessionPayload = Depends(require_local_session),
):
    """The sandbox mode in effect on this device, and whether the account exists."""
    return make_api_response(
        success=True,
        message="Sandbox mode retrieved successfully",
        data=_sandbox_state(),
    )


@router.put("/sandbox")
async def set_sandbox_mode_endpoint(
    payload: dict[str, Any],
    session: LocalSessionPayload = Depends(require_local_session),
):
    """Set the device sandbox mode and restart Desktop Commander under it."""
    try:
        mode = write_sandbox_mode(str(payload.get("mode", "")))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    scope = _scope(session)
    # Desktop Commander runs under the identity chosen at launch, so it has to
    # be restarted for the new mode to take effect.
    await _reload_manager(scope)
    await _refresh_runtime_bridge_catalogs_if_connected(scope)
    return make_api_response(
        success=True,
        message=f"Sandbox mode set to {mode}",
        data=_sandbox_state(),
    )


@router.get("/tools")
async def list_mcp_tools(
    server_name: str | None = Query(
        None,
        alias="serverName",
        description="Filter by server name",
    ),
    session: LocalSessionPayload = Depends(require_local_session),
):
    manager = get_mcp_manager(_scope(session))
    await manager.initialize()
    # Scope the LOAD, not a response-layer filter: a scoped request reads only
    # the requested server's tools via the dedicated accessor.
    if server_name:
        _require_known_server(manager, server_name)
        source = manager.get_tools_by_server(server_name)
    else:
        source = manager.get_all_tools()
    tools = [_tool_payload(tool) for tool in source]
    return make_api_response(
        success=True,
        message="MCP tools retrieved successfully",
        data={
            "tools": tools,
            "totalCount": len(tools),
            "serversCount": (1 if server_name else len({tool["serverName"] for tool in tools})),
            "catalogVersion": _catalog_version(tools),
        },
    )


@router.get("/servers/{server_name}/tools")
async def list_mcp_server_tools(
    server_name: str,
    session: LocalSessionPayload = Depends(require_local_session),
):
    """Server-scoped tool listing for exactly one local MCP server.

    Loads only the named server's tools (never the full catalog) and returns the
    applied scope plus a deterministic catalog version, mirroring the canonical
    ``GET /mcp/servers/{server_name}/tools`` contract — including 404 for an
    unknown or disabled server, so it stays distinguishable from a known server
    that currently exposes zero tools.
    """
    manager = get_mcp_manager(_scope(session))
    await manager.initialize()
    _require_known_server(manager, server_name)
    tools = [_tool_payload(tool) for tool in manager.get_tools_by_server(server_name)]
    return make_api_response(
        success=True,
        message=f"MCP tools for '{server_name}' retrieved successfully",
        data={
            "tools": tools,
            "totalCount": len(tools),
            "serversCount": 1,
            "scope": {"kind": "server", "serverName": server_name},
            "catalogVersion": _catalog_version(tools),
        },
    )


@router.get("/tools/{tool_name}")
async def get_mcp_tool(
    tool_name: str,
    server_name: str | None = Query(
        None,
        alias="serverName",
        description="Owning server; required when several servers expose this name",
    ),
    session: LocalSessionPayload = Depends(require_local_session),
):
    manager = get_mcp_manager(_scope(session))
    await manager.initialize()
    tool = _resolve_manager_tool(manager, tool_name, server_name=server_name)
    if tool is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="MCP tool not found",
        )
    return make_api_response(
        success=True,
        message=f"Tool '{tool_name}' details retrieved successfully",
        data={
            "name": tool["name"],
            "description": tool["description"],
            "argsSchema": tool["argsSchema"],
            "serverName": tool["serverName"],
        },
    )


@router.post("/tools/{tool_name}/execute")
async def execute_mcp_tool(
    tool_name: str,
    payload: MCPToolExecuteRequest,
    session: LocalSessionPayload = Depends(require_local_session),
):
    """Run one read of this device's own servers, for the settings tester.

    A tool that may change something is refused: only a chat can have it approved.
    A server's word that its tool reads counts only for a tool the operator listed.
    """
    manager = get_mcp_manager(_scope(session))
    await manager.initialize()
    tool = _resolve_manager_tool(
        manager,
        tool_name,
        server_name=payload.server_name,
        qualified_tool_id=payload.qualified_tool_id,
    )
    if tool is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="MCP tool not found",
        )
    if not tool["readOnly"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Tool '{tool_name}' does not say that it only reads, so it can only run "
                "in a chat, where it can be approved"
            ),
        )
    if not tool["trustedRead"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Tool '{tool['qualifiedId']}' is not trusted to only read. Use it in a chat, or "
                "check it and add that ID to CLIENT_TRUSTED_READ_TOOLS in the sidecar's settings"
            ),
        )
    try:
        arguments = prepare_mcp_arguments(tool["argsSchema"], payload.arguments)
    except InvalidToolArgumentsError as exc:
        raise HTTPException(
            status_code=422, detail=str(exc)
        ) from exc

    started_at = time.perf_counter()
    result = category = error = None
    try:
        result = await manager.call_tool(qualified_tool_id=tool["qualifiedId"], arguments=arguments)
    except Exception as exc:
        logger.warning("Tester call of %s failed", tool["qualifiedId"], exc_info=True)
        category = _failure_category(exc)
        error = f"The tool did not answer ({category}). The sidecar log has the details."
    if isinstance(result, FailedToolContent):
        category, error = "tool_failure", "The tool reported a failure."
    result, _ = cap_tool_result(
        result,
        max_text_bytes=DEFAULT_MAX_RESULT_TEXT_BYTES,
        max_media_bytes=DEFAULT_MAX_RESULT_MEDIA_BYTES,
    )
    return make_api_response(
        success=error is None,
        message=(
            f"Tool '{tool_name}' executed successfully"
            if error is None
            else f"Tool '{tool_name}' execution failed: {error}"
        ),
        data={
            "success": error is None,
            "result": result,
            "error": error,
            "errorCategory": category,
            "executionTime": time.perf_counter() - started_at,
            "toolName": tool_name,
            "serverName": tool["serverName"],
            "qualifiedId": tool["qualifiedId"],
        },
    )


def _failure_category(exc: Exception) -> str:
    """How a call broke, never with what text: that can hold a credential."""
    if isinstance(exc, McpError) and exc.error.code == CONNECTION_CLOSED:
        return RUNTIME_ERROR_TOOL_CONNECTION_LOST
    if isinstance(exc, SensitivePathError):
        return RUNTIME_ERROR_SENSITIVE_PATH
    return type(exc).__name__


@router.post("/reload", include_in_schema=False)
async def reload_mcp(
    session: LocalSessionPayload = Depends(require_local_session),
):
    scope = _scope(session)
    await _reload_manager(scope)
    await _refresh_runtime_bridge_catalogs_if_connected(scope)
    return make_api_response(
        success=True,
        message="MCP configuration reloaded",
        data={"message": "MCP configuration reloaded"},
    )
