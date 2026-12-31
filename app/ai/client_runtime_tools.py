from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from cachetools import TTLCache
from langchain_core.tools import BaseTool, StructuredTool

from app.core.config import settings
from app.core.mcp_adapter_utils import FailedToolContent, failed_text
from app.services.client_device_service import ClientDeviceService
from shared.runtime_results import cap_tool_result

from .client_runtime_errors import client_runtime_error_from_response, not_sent
from .text_normalization import sanitize_identifier
from .tool_context import get_tool_context
from .tool_execution_policy import get_current_tool_policy

logger = logging.getLogger(__name__)

# Tool origin constants for clean separation between server and client tools
TOOL_ORIGIN_CLIENT_MCP = "client_mcp"  # MCP tools running on a client device
TOOL_ORIGIN_CLIENT_SKILL = "client_skill"  # Skill capability tools running on a client device

# Catalog entry "origin" values a client-synced tool entry may carry.
_CATALOG_ORIGINS = frozenset({"mcp", "skill"})

# Prefix used for client tool exposed names to prevent collision with server tools
CLIENT_TOOL_PREFIX = "client__"


def make_tool_instance_id(
    device_id: str,
    session_id: str,
    qualified_tool_id: str,
    catalog_version: int,
    source_hash: str = "",
) -> str:
    """
    Build an opaque, stable identifier for a specific tool capability binding.

    Built from a truncated SHA-256 of the device, session, qualified id,
    catalog version, and optional skill source hash.
    Note: catalog_version is session-scoped and resets to 0 when a new
    session starts, so the same tool name from a reconnected sidecar gets
    a new tool_instance_id even if the catalog entry is identical.
    """
    composite = f"{device_id}:{session_id}:{qualified_tool_id}:{catalog_version}:{source_hash}"
    return hashlib.sha256(composite.encode()).hexdigest()[:16]


_CLIENT_TOOL_CACHE = TTLCache(
    maxsize=512,
    ttl=max(1, settings.client_runtime_catalog_cache_ttl_seconds),
)


@dataclass(frozen=True)
class ClientRuntimeToolSpec:
    """Sanitized description of a client-local tool synced from a device runtime."""

    name: str
    description: str
    origin: str
    server_name: str | None
    qualified_tool_id: str
    input_schema: dict[str, Any]
    exposed_name: str
    tool_instance_id: str = ""
    mutation: bool = False
    read_only: bool = False
    source_hash: str = ""

    @property
    def tool_origin(self) -> str:
        return TOOL_ORIGIN_CLIENT_SKILL if self.origin == "skill" else TOOL_ORIGIN_CLIENT_MCP


def _sanitize_name_token(value: str | None) -> str:
    return sanitize_identifier(value)


def _normalize_input_schema(schema: Any) -> dict[str, Any]:
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}

    normalized = dict(schema)
    normalized.setdefault("type", "object")
    normalized.setdefault("properties", {})
    return normalized


def _build_exposed_name(raw_entry: dict[str, Any], seen: set[str]) -> str:
    """
    Build a unique exposed name for a client tool.

    Client tools always get the CLIENT_TOOL_PREFIX to ensure they cannot collide
    with server-side MCP tools or internal tools.
    """
    origin = str(raw_entry.get("origin") or "").strip().lower()
    base_name = _sanitize_name_token(raw_entry.get("name"))
    server_name = _sanitize_name_token(raw_entry.get("server_name"))
    if origin not in _CATALOG_ORIGINS or not server_name:
        raise ValueError("Client runtime tool entries must come from MCP servers or skills.")

    candidate = f"{CLIENT_TOOL_PREFIX}{server_name}__{base_name}"

    if candidate not in seen:
        seen.add(candidate)
        return candidate

    suffix = 2
    while f"{candidate}_{suffix}" in seen:
        suffix += 1

    unique_name = f"{candidate}_{suffix}"
    seen.add(unique_name)
    return unique_name


def _parse_tool_specs(catalog: dict[str, Any]) -> list[ClientRuntimeToolSpec]:
    raw_tools = catalog.get("tools", []) if isinstance(catalog, dict) else []
    if not isinstance(raw_tools, list):
        return []

    seen_names: set[str] = set()
    parsed: list[ClientRuntimeToolSpec] = []

    for raw_entry in raw_tools:
        if not isinstance(raw_entry, dict):
            continue

        qualified_tool_id = str(raw_entry.get("qualified_id") or "").strip()
        name = str(raw_entry.get("name") or "").strip()
        origin = str(raw_entry.get("origin") or "").strip().lower()
        server_name = (
            str(raw_entry.get("server_name")).strip() if raw_entry.get("server_name") else None
        )
        if not qualified_tool_id or not name or origin not in _CATALOG_ORIGINS or not server_name:
            continue

        description = str(raw_entry.get("description") or "").strip() or (
            f"Execute the client-local tool '{name}'."
        )
        try:
            exposed_name = _build_exposed_name(raw_entry, seen_names)
        except ValueError:
            continue

        parsed.append(
            ClientRuntimeToolSpec(
                name=name,
                description=description,
                origin=origin,
                server_name=server_name,
                qualified_tool_id=qualified_tool_id,
                input_schema=_normalize_input_schema(raw_entry.get("input_schema")),
                exposed_name=exposed_name,
                tool_instance_id=str(raw_entry.get("tool_instance_id") or ""),
                mutation=bool(raw_entry.get("mutation")),
                read_only=raw_entry.get("read_only") is True,
                source_hash=str(raw_entry.get("source_hash") or ""),
            )
        )

    return parsed


def exposed_names_by_qualified_id(catalog: dict[str, Any]) -> dict[str, str]:
    """Model-callable names keyed by qualified id, exactly as runtime tools get them.

    Entries the runtime parser rejects are absent; nothing guesses a fallback name.
    """
    names: dict[str, str] = {}
    for spec in _parse_tool_specs(catalog):
        names.setdefault(spec.qualified_tool_id, spec.exposed_name)
    return names


def get_exposed_client_tool_name(
    catalog: dict[str, Any],
    qualified_tool_id: str,
) -> str | None:
    """Resolve the exact model-callable name for one current catalog entry."""
    return exposed_names_by_qualified_id(catalog).get(qualified_tool_id)


def bound_tool_instance_id(
    spec: ClientRuntimeToolSpec,
    *,
    device_id: str,
    session_id: str,
    catalog_version: int,
) -> str:
    """The capability id a runtime tool for ``spec`` carries.

    The sidecar's own id when it sent one, otherwise one derived from the binding.
    """
    return spec.tool_instance_id or make_tool_instance_id(
        device_id=device_id,
        session_id=session_id,
        qualified_tool_id=spec.qualified_tool_id,
        catalog_version=catalog_version,
        source_hash=spec.source_hash,
    )


# Model-facing guard errors. FR-2: mention only this chat session's client,
# never device identifiers or the existence of other clients.
_ERR_TOOL_NOT_THIS_SESSION = (
    "Tool unavailable: this tool belongs to a client that is not connected to "
    "this chat session. Continue without it and let the user know."
)
_ERR_CLIENT_DISCONNECTED = (
    "Tool unavailable: this chat session's client is not connected right now. "
    "Continue without the tool and let the user know."
)
_ERR_CLIENT_RECONNECTED = (
    "Tool unavailable: this chat session's client reconnected after tools were "
    "prepared. Ask the user to resend the request to use the refreshed tools."
)


def client_dispatch_timeouts() -> tuple[float, float]:
    """``(execution, response)`` seconds for one client dispatch.

    The current tool policy wins per field; the runtime bridge timeout fills
    whichever the policy leaves unset.
    """
    policy = get_current_tool_policy()
    fallback = float(settings.client_runtime_ws_timeout_seconds)
    execution = getattr(policy, "client_execution_timeout_seconds", None)
    response = getattr(policy, "client_response_timeout_seconds", None)
    return (
        execution if execution is not None else fallback,
        response if response is not None else fallback,
    )


def _build_tool(
    *,
    spec: ClientRuntimeToolSpec,
    bound_user_id: str,
    bound_device_id: str,
    bound_session_id: str,
    bound_catalog_version: int,
) -> BaseTool:
    async def _dispatch_client_tool(**kwargs: Any) -> Any:
        # Guard failures return tool error results instead of raising (FR-4)
        # so the model can explain the situation and the turn completes.
        ctx = get_tool_context()
        context_device_id = str(ctx.device_id) if ctx.device_id else None

        if context_device_id != bound_device_id:
            logger.warning(
                "Blocked client tool '%s': bound to device %s but execution "
                "context carries device %s",
                spec.exposed_name,
                bound_device_id,
                context_device_id,
            )
            return not_sent(_ERR_TOOL_NOT_THIS_SESSION)

        session = ClientDeviceService.lookup_active_session(UUID(bound_device_id))
        if session is None or str(session.user_id) != bound_user_id:
            logger.warning(
                "Blocked client tool '%s': no active session for device %s and "
                "user %s at dispatch time",
                spec.exposed_name,
                bound_device_id,
                bound_user_id,
            )
            return not_sent(_ERR_CLIENT_DISCONNECTED)

        if session.session_id != bound_session_id:
            logger.warning(
                "Blocked client tool '%s': device %s session changed after "
                "binding (bound=%s, active=%s)",
                spec.exposed_name,
                bound_device_id,
                bound_session_id,
                session.session_id,
            )
            return not_sent(_ERR_CLIENT_RECONNECTED)

        try:
            execution_timeout_seconds, response_timeout_seconds = client_dispatch_timeouts()
            response = await ClientDeviceService.dispatch_tool_call(
                user_id=bound_user_id,
                device_id=bound_device_id,
                tool_name=spec.name,
                qualified_tool_id=spec.qualified_tool_id,
                arguments=kwargs,
                execution_timeout_seconds=execution_timeout_seconds,
                response_timeout_seconds=response_timeout_seconds,
                bound_session_id=bound_session_id,
                bound_catalog_version=bound_catalog_version,
                tool_instance_id=tool_instance_id,
                mutation_approved=spec.mutation,
            )
        except RuntimeError as exc:
            # The client disconnected or re-synced between the guard above and
            # the dispatch itself; degrade to a tool error, never crash the turn.
            logger.warning(
                "Client tool '%s' dispatch rejected for device %s: %s",
                spec.exposed_name,
                bound_device_id,
                exc,
            )
            return not_sent(_ERR_CLIENT_DISCONNECTED)

        if not response.get("success", False):
            raise client_runtime_error_from_response(response)

        # Returned as the sidecar sent it -- usually MCP content blocks -- so
        # rendering reads the text out of them and never shows the model a
        # JSON envelope or an image's base64. The sidecar caps its reply to
        # these budgets; the cap is repeated for an older sidecar that did not.
        result, _ = cap_tool_result(
            response.get("result"),
            max_text_bytes=settings.client_runtime_max_tool_result_size_bytes,
            max_media_bytes=settings.client_runtime_max_tool_result_media_bytes,
        )
        if response.get("tool_failed"):
            if isinstance(result, dict):
                return {**result, "isError": True}
            if isinstance(result, list):
                return FailedToolContent(result)
            return failed_text(str(result))
        return result

    description = (
        f"[Client device tool] {spec.description} "
        f"(origin={spec.tool_origin}, qualified_id={spec.qualified_tool_id})"
    )

    tool_instance_id = bound_tool_instance_id(
        spec,
        device_id=bound_device_id,
        session_id=bound_session_id,
        catalog_version=bound_catalog_version,
    )

    return StructuredTool.from_function(
        coroutine=_dispatch_client_tool,
        name=spec.exposed_name,
        description=description,
        args_schema=spec.input_schema,
        infer_schema=False,
        metadata={
            # Core identification - marks this as a client-side tool
            "client_runtime": True,
            "is_client_tool": True,  # Explicit flag for filtering
            # Device binding - tools are scoped to a specific device session
            "device_id": bound_device_id,
            "user_id": bound_user_id,
            "session_id": bound_session_id,
            "catalog_version": bound_catalog_version,
            # Opaque capability identifier for dispatch/audit validation
            "tool_instance_id": tool_instance_id,
            # Tool origin classification for clean separation
            "tool_origin": spec.tool_origin,  # TOOL_ORIGIN_CLIENT_MCP / TOOL_ORIGIN_CLIENT_SKILL
            "catalog_origin": spec.origin,  # Raw catalog entry origin: "mcp" or "skill"
            # Original tool identification for dispatch
            "server_name": spec.server_name,  # MCP server name on client
            "qualified_tool_id": spec.qualified_tool_id,  # e.g., "desktop_commander::start_process"
            "source_tool_name": spec.name,  # Original tool name before prefixing
            "mutation": spec.mutation,  # Skill capability mutation flag (Task 9 HITL gate)
            # What lets a background turn repeat the call after a crash
            "read_only": spec.read_only,
            "source_hash": spec.source_hash,
        },
    )


def get_active_client_runtime_session(
    *,
    user_id: str | None,
    device_id: str | None,
):
    """Return the validated active runtime session for a specific user/device."""
    if not settings.enable_client_runtime_bridge or not user_id or not device_id:
        return None

    try:
        device_uuid = UUID(str(device_id))
    except Exception:
        logger.warning("Invalid device_id passed to client runtime session lookup: %s", device_id)
        return None

    session = ClientDeviceService.lookup_active_session(device_uuid)
    if session is None or str(session.user_id) != str(user_id):
        return None
    return session


def get_client_runtime_tools(
    *,
    user_id: str | None,
    device_id: str | None,
) -> list[BaseTool]:
    """
    Return the client-local tools currently available for a specific request device.

    The returned tool list is cached per `(user_id, device_id, session_id, catalog_version)`
    so the graph can rebuild bindings cheaply while still invalidating when the client
    runtime reconnects or resyncs its catalog.
    """
    session = get_active_client_runtime_session(user_id=user_id, device_id=device_id)
    if session is None:
        return []

    if not session.tool_catalog:
        return []

    cache_key = session.get_tool_cache_key()
    cached = _CLIENT_TOOL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    tool_specs = _parse_tool_specs(session.tool_catalog)
    tools = [
        _build_tool(
            spec=spec,
            bound_user_id=str(session.user_id),
            bound_device_id=str(session.device_id),
            bound_session_id=session.session_id,
            bound_catalog_version=session.tool_catalog_version,
        )
        for spec in tool_specs
    ]

    _CLIENT_TOOL_CACHE[cache_key] = tools
    return tools


def is_client_tool(tool: BaseTool) -> bool:
    """Whether ``tool`` runs on a connected device rather than the server."""
    metadata = getattr(tool, "metadata", None) or {}

    # Check explicit flag first
    if metadata.get("is_client_tool"):
        return True

    # Fallback: check for client_runtime marker
    if metadata.get("client_runtime"):
        return True

    # Fallback: check name prefix
    tool_name = getattr(tool, "name", "") or ""
    return bool(tool_name.startswith(CLIENT_TOOL_PREFIX))


def get_client_tool_device_id(tool: BaseTool) -> str | None:
    """The device a client tool is bound to; None for any other tool."""
    if not is_client_tool(tool):
        return None

    metadata = getattr(tool, "metadata", None) or {}
    return metadata.get("device_id")
