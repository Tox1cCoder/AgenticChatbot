"""Authorized deferred-tool catalogs, exact name resolution and shared loading.

Discovery (``tool_search``), exact selection (``tool_search(select=[...])``) and
skill activation all load deferred tools through :func:`load_selection`, so they
share one authorization policy, one identity check and one capacity rule.

The flow is: acquire a :class:`ToolCatalogSnapshot` filtered by a
:class:`ToolLoadingPolicy`, resolve exact names against it with the pure
:func:`resolve_selection`, then load the resolved references. The policy is
applied again during resolution, so a hand-built snapshot cannot bypass it.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass, field
from typing import Any

from ..core.config import settings
from .client_runtime_tools import get_active_client_runtime_session, get_client_runtime_tools
from .client_tool_catalog import ClientToolDescriptor, ClientToolReference, get_client_tool_catalog
from .deferred_tool_state import get_deferred_tool_state
from .mcp_registry import get_global_mcp_manager, get_mcp_tools_generation
from .mcp_tool_catalog import ToolDescriptor, ToolReference, get_tool_catalog
from .tool_context import ToolContext
from .tool_scope import is_client_only_scope

logger = logging.getLogger(__name__)

#: Providers the product web tools own end to end. ``web_search``, ``web_open``
#: carry the turn budget, date anchoring, evidence bounds, and validated image
#: preparation; a model that can reach the raw tool bypasses all of them.
#: Unqualified names on purpose — exclusions compare bare raw and public names,
#: so a ``server::tool`` spec here would match nothing.
RAW_WEB_TOOL_NAMES = frozenset(
    {
        "tavily_search",
        "tavily_extract",
        "brave_image_search",
    }
)

#: ``unavailable_reason`` values a loaded-or-not result can carry.
REASON_NO_CONVERSATION = "no_conversation"
REASON_NO_CLIENT_SESSION = "client_not_connected"
REASON_CLIENT_CHANGED = "client_tools_changed"
REASON_SERVER_CHANGED = "server_tools_changed"
REASON_NOT_BINDABLE = "not_bindable"


def ordinary_excluded_tool_names(
    excluded_tool_names: set[str] | frozenset[str] | None = None,
    *,
    allow_raw_web_tools: bool = False,
) -> set[str]:
    """Merge the raw-provider denylist into a caller's exclusions.

    ``allow_raw_web_tools`` is the authorized diagnostic opt-in. It is a
    server-side keyword rather than a request field on purpose: nothing a model
    or a client sends can set it.
    """

    excluded = set(excluded_tool_names or ())
    if not allow_raw_web_tools:
        excluded |= RAW_WEB_TOOL_NAMES
    return excluded


@dataclass(frozen=True)
class ToolLoadingPolicy:
    """Which deferred tools one request may see and load.

    ``None`` allowlists are unrestricted; empty ones admit nothing. Raw web
    providers are always excluded unless ``allow_raw_web_tools`` is set.
    """

    server_allowlist: tuple[str, ...] | None = None
    client_allowlist: tuple[str, ...] | None = None
    excluded_tool_names: frozenset[str] = frozenset()
    allow_raw_web_tools: bool = False

    @property
    def exclusions(self) -> frozenset[str]:
        return frozenset(
            ordinary_excluded_tool_names(
                self.excluded_tool_names, allow_raw_web_tools=self.allow_raw_web_tools
            )
        )


def loading_policy(
    *,
    server_allowlist: list[str] | tuple[str, ...] | None = None,
    client_allowlist: list[str] | tuple[str, ...] | None = None,
    excluded_tool_names: set[str] | frozenset[str] | None = None,
    allow_raw_web_tools: bool = False,
) -> ToolLoadingPolicy:
    """Build a policy from the list-typed allowlists agents already carry."""
    return ToolLoadingPolicy(
        server_allowlist=None if server_allowlist is None else tuple(server_allowlist),
        client_allowlist=None if client_allowlist is None else tuple(client_allowlist),
        excluded_tool_names=frozenset(excluded_tool_names or ()),
        allow_raw_web_tools=allow_raw_web_tools,
    )


@dataclass(frozen=True)
class ToolCatalogSnapshot:
    """Authorized descriptors captured for one request, with their identities."""

    server_tools: tuple[ToolDescriptor, ...]
    client_tools: tuple[ClientToolDescriptor, ...]
    server_generation: int
    client_session_id: str | None
    client_catalog_version: int | None


@dataclass
class Selection:
    """The outcome of resolving exact names; results are filled in by loading."""

    server_refs: list[ToolReference] = field(default_factory=list)
    client_refs: list[ClientToolReference] = field(default_factory=list)
    results: list[dict[str, Any]] = field(default_factory=list)
    not_found: list[str] = field(default_factory=list)
    ambiguous: dict[str, list[str]] = field(default_factory=dict)
    excluded: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Policy predicates
# ---------------------------------------------------------------------------


def server_tool_allowed(descriptor: ToolDescriptor, policy: ToolLoadingPolicy) -> bool:
    if policy.server_allowlist is None:
        return True
    allowed = set(policy.server_allowlist)
    return bool(
        {
            descriptor.tool_name,
            descriptor.server_name,
            f"{descriptor.server_name}::{descriptor.tool_name}",
            descriptor.get_call_name(),
        }
        & allowed
    )


def client_tool_allowed(descriptor: ClientToolDescriptor, policy: ToolLoadingPolicy) -> bool:
    if policy.client_allowlist is None:
        return True
    allowed = set(policy.client_allowlist)
    return bool(
        {
            descriptor.tool_name,
            descriptor.server_name,
            descriptor.qualified_tool_id,
            descriptor.tool_instance_id,
        }
        & allowed
    )


def server_tool_excluded(descriptor: ToolDescriptor, policy: ToolLoadingPolicy) -> bool:
    return bool({descriptor.tool_name, descriptor.get_call_name()} & policy.exclusions)


def client_tool_excluded(descriptor: ClientToolDescriptor, policy: ToolLoadingPolicy) -> bool:
    names = {descriptor.tool_name, descriptor.source_tool_name} - {""}
    return bool(names & policy.exclusions)


def visible_server_tools(
    snapshot: ToolCatalogSnapshot, policy: ToolLoadingPolicy
) -> list[ToolDescriptor]:
    """Authorized, non-excluded server descriptors: what discovery may rank or count."""
    return [
        tool
        for tool in snapshot.server_tools
        if server_tool_allowed(tool, policy) and not server_tool_excluded(tool, policy)
    ]


def visible_client_tools(
    snapshot: ToolCatalogSnapshot, policy: ToolLoadingPolicy
) -> list[ClientToolDescriptor]:
    """Client counterpart of :func:`visible_server_tools`."""
    return [
        tool
        for tool in snapshot.client_tools
        if client_tool_allowed(tool, policy) and not client_tool_excluded(tool, policy)
    ]


# ---------------------------------------------------------------------------
# Snapshot acquisition
# ---------------------------------------------------------------------------


async def load_server_catalog() -> Any | None:
    """The live server catalog, or None when it cannot be read."""
    try:
        return await get_tool_catalog(await get_global_mcp_manager())
    except Exception as exc:
        logger.error("Server tool catalog unavailable for this request: %s", exc)
        return None


def load_client_catalog(ctx: ToolContext) -> Any | None:
    """The requesting device's client catalog, or None without a usable session."""
    if not (ctx.device_id and ctx.user_id):
        return None
    try:
        return get_client_tool_catalog(str(ctx.device_id), str(ctx.user_id))
    except Exception as exc:
        logger.warning("Client tool catalog unavailable for this request: %s", exc)
        return None


def snapshot_from_catalogs(
    *,
    server_catalog: Any | None,
    client_catalog: Any | None,
    policy: ToolLoadingPolicy,
) -> ToolCatalogSnapshot:
    """Copy the authorized descriptors of already-read catalogs.

    A missing catalog yields an empty origin. Allowlists are applied here with
    their exact meaning, rather than through the catalogs' own allowlist
    parameters, which treat an empty list as unrestricted.
    """
    server_tools: tuple[ToolDescriptor, ...] = ()
    generation = get_mcp_tools_generation()
    if server_catalog is not None:
        generation = server_catalog.generation
        server_tools = tuple(
            dataclasses.replace(tool)
            for tool in server_catalog.list_all()
            if server_tool_allowed(tool, policy)
        )

    client_tools: tuple[ClientToolDescriptor, ...] = ()
    session_id = getattr(client_catalog, "session_id", None) or None
    version = getattr(client_catalog, "catalog_version", None) if session_id else None
    if session_id:
        client_tools = tuple(
            dataclasses.replace(tool)
            for tool in client_catalog.list_all()
            if client_tool_allowed(tool, policy)
        )
    return ToolCatalogSnapshot(
        server_tools=server_tools,
        client_tools=client_tools,
        server_generation=generation,
        client_session_id=session_id,
        client_catalog_version=version,
    )


async def acquire_tool_catalog_snapshot(
    *,
    ctx: ToolContext,
    policy: ToolLoadingPolicy,
) -> ToolCatalogSnapshot:
    """Copy the request's authorized server and client descriptors.

    A client-only scope never sees server tools, even without a device. A
    catalog failure empties only the affected origin; it never widens the
    policy or falls back to another device.
    """
    client_only = is_client_only_scope(device_id=ctx.device_id, tool_scope=ctx.tool_scope)
    server_catalog = None if client_only else await load_server_catalog()
    return snapshot_from_catalogs(
        server_catalog=server_catalog,
        client_catalog=load_client_catalog(ctx),
        policy=policy,
    )


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


def _public_result(descriptor: ToolDescriptor | ClientToolDescriptor) -> dict[str, Any]:
    result = descriptor.to_search_result()
    result["arg_hints"] = " ".join(str(result.get("arg_hints") or "").split())
    return result


def _server_reference(descriptor: ToolDescriptor) -> ToolReference:
    return ToolReference(
        tool_name=descriptor.tool_name,
        server_name=descriptor.server_name,
        call_name=descriptor.get_call_name(),
    )


def _client_reference(descriptor: ClientToolDescriptor) -> ClientToolReference:
    return ClientToolReference(
        tool_name=descriptor.tool_name,
        server_name=descriptor.server_name,
        device_id=descriptor.device_id,
        session_id=descriptor.session_id,
        catalog_version=descriptor.catalog_version,
        tool_instance_id=descriptor.tool_instance_id,
    )


def _add_resolved(
    selection: Selection,
    descriptor: ToolDescriptor | ClientToolDescriptor,
    seen: set[str],
) -> None:
    public_name = (
        descriptor.get_call_name()
        if isinstance(descriptor, ToolDescriptor)
        else descriptor.tool_name
    )
    if public_name in seen:
        return
    seen.add(public_name)
    if isinstance(descriptor, ToolDescriptor):
        selection.server_refs.append(_server_reference(descriptor))
    else:
        selection.client_refs.append(_client_reference(descriptor))
    selection.results.append(_public_result(descriptor))


def _resolve_one(
    name: str,
    *,
    servers: list[ToolDescriptor],
    clients: list[ClientToolDescriptor],
    policy: ToolLoadingPolicy,
) -> tuple[str, Any]:
    """Classify one name as ``("tool", d)``, ``("excluded", None)``, ``("ambiguous", aliases)``
    or ``("not_found", None)``. Only authorized descriptors are ever consulted."""
    public = [tool for tool in servers if tool.get_call_name() == name]
    public += [tool for tool in clients if tool.tool_name == name]
    if public:
        descriptor = public[0]
        excluded = (
            server_tool_excluded(descriptor, policy)
            if isinstance(descriptor, ToolDescriptor)
            else client_tool_excluded(descriptor, policy)
        )
        return ("excluded", None) if excluded else ("tool", descriptor)

    shorthand = [tool for tool in servers if tool.tool_name == name]
    visible = [tool for tool in shorthand if not server_tool_excluded(tool, policy)]
    if len(visible) > 1:
        return "ambiguous", sorted(tool.get_call_name() for tool in visible)
    if visible:
        return "tool", visible[0]
    if shorthand:
        return "excluded", None
    return "not_found", None


def resolve_selection(
    names: list[str],
    *,
    snapshot: ToolCatalogSnapshot,
    policy: ToolLoadingPolicy,
) -> Selection:
    """Resolve exact names against the snapshot, without ranking or I/O.

    Exact public names win over raw server-name shorthand. A forbidden name is
    ``not_found`` before exclusion or ambiguity is considered, so nothing about
    a tool outside the policy reaches the output.
    """
    servers = [tool for tool in snapshot.server_tools if server_tool_allowed(tool, policy)]
    clients = [tool for tool in snapshot.client_tools if client_tool_allowed(tool, policy)]
    selection = Selection()
    seen: set[str] = set()
    for name in dict.fromkeys(names):
        outcome, value = _resolve_one(name, servers=servers, clients=clients, policy=policy)
        if outcome == "tool":
            _add_resolved(selection, value, seen)
        elif outcome == "ambiguous":
            selection.ambiguous[name] = value
        elif outcome == "excluded":
            selection.excluded.append(name)
        else:
            selection.not_found.append(name)
    return selection


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def find_server_runtime_tool(manager: Any, tool_name: str, server_name: str) -> Any | None:
    """The manager's live tool for a raw name on one server, or None.

    Reads the manager's full index rather than an agent's filtered tool list,
    so a deferred tool can be bound even when the agent's initial list omits it.
    """
    for candidate in getattr(manager, "_tool_index", {}).get(tool_name, []):
        if manager.get_server_for_tool(candidate) == server_name:
            return candidate
    for candidate in getattr(manager, "_server_tools", {}).get(server_name, []):
        if getattr(candidate, "name", None) == tool_name:
            return candidate
    return None


async def _bindable_server_refs(
    refs: list[ToolReference], snapshot: ToolCatalogSnapshot
) -> tuple[list[ToolReference], str | None]:
    """Refs whose live counterpart exists in the snapshot's server generation."""
    if not refs:
        return [], None
    try:
        manager = await get_global_mcp_manager()
    except Exception as exc:
        logger.warning("MCP manager unavailable while loading tools: %s", exc)
        return [], REASON_NOT_BINDABLE
    # Checked after the await: a reload while the manager was being acquired
    # would otherwise vouch for the new generation's tools under old references.
    if get_mcp_tools_generation() != snapshot.server_generation:
        return [], REASON_SERVER_CHANGED
    bindable = [
        ref
        for ref in refs
        if find_server_runtime_tool(manager, ref.tool_name, ref.server_name) is not None
    ]
    return bindable, None


def _active_client_session(ctx: ToolContext) -> Any | None:
    return get_active_client_runtime_session(
        user_id=str(ctx.user_id) if ctx.user_id else None,
        device_id=str(ctx.device_id) if ctx.device_id else None,
    )


def _client_session_matches(ctx: ToolContext, snapshot: ToolCatalogSnapshot) -> bool:
    session = _active_client_session(ctx)
    return bool(
        session is not None
        and snapshot.client_session_id
        and session.session_id == snapshot.client_session_id
        and session.tool_catalog_version == snapshot.client_catalog_version
    )


def _bindable_client_refs(
    refs: list[ClientToolReference], snapshot: ToolCatalogSnapshot, ctx: ToolContext
) -> tuple[list[ClientToolReference], str | None]:
    """Refs whose exact runtime instance is live in the snapshot's session."""
    if not refs:
        return [], None
    if not (ctx.device_id and ctx.user_id):
        return [], REASON_NO_CLIENT_SESSION
    if not _client_session_matches(ctx, snapshot):
        return [], REASON_CLIENT_CHANGED
    runtime: set[tuple[str, str]] = set()
    for tool in get_client_runtime_tools(user_id=str(ctx.user_id), device_id=str(ctx.device_id)):
        metadata = getattr(tool, "metadata", None) or {}
        if metadata.get("session_id") == snapshot.client_session_id:
            runtime.add((str(getattr(tool, "name", "")), str(metadata.get("tool_instance_id"))))
    bindable = [
        ref
        for ref in refs
        if ref.device_id == str(ctx.device_id) and (ref.tool_name, ref.tool_instance_id) in runtime
    ]
    return bindable, None


def _check_capacity(selection: Selection) -> None:
    capacity = settings.mcp_tool_search_max_loaded_tools_per_conversation
    for origin, refs in (("server", selection.server_refs), ("client", selection.client_refs)):
        if len(refs) > capacity:
            raise ValueError(
                f"Cannot load {len(refs)} {origin} tools at once; at most {capacity} "
                f"{origin} tools can be loaded in this conversation."
            )


def _mark_results(
    selection: Selection,
    loaded: set[str],
    reasons: dict[str, str],
) -> None:
    for result in selection.results:
        name = result["tool_name"]
        result["is_loaded"] = name in loaded
        result.pop("unavailable_reason", None)
        if name not in loaded:
            result["unavailable_reason"] = reasons.get(name, REASON_NOT_BINDABLE)


async def load_selection(
    selection: Selection,
    *,
    snapshot: ToolCatalogSnapshot,
    ctx: ToolContext,
    policy: ToolLoadingPolicy,
) -> set[str]:
    """Load a resolved selection into the conversation; return retained public names.

    Capacity is checked per origin before anything changes, and raises
    ``ValueError`` when either origin's request is too large. Identity is checked
    against the snapshot before loading and again afterwards: a reconnect or a
    catalog republish leaves the affected results unloaded rather than binding a
    different tool under an old name. Execution-time approval is unaffected.
    """
    del policy  # The selection was resolved under it; loading adds no new scope.
    _check_capacity(selection)
    if not ctx.conversation_id:
        reasons = dict.fromkeys(_public_names(selection), REASON_NO_CONVERSATION)
        _mark_results(selection, set(), reasons)
        return set()

    server_refs, server_reason = await _bindable_server_refs(selection.server_refs, snapshot)
    client_refs, client_reason = _bindable_client_refs(selection.client_refs, snapshot, ctx)
    retained_server, retained_client = get_deferred_tool_state().load_batch(
        conversation_id=ctx.conversation_id,
        agent_key=ctx.agent_key,
        server_refs=server_refs,
        client_refs=client_refs,
        device_id=str(ctx.device_id) if ctx.device_id else None,
        session_id=snapshot.client_session_id,
        user_id=str(ctx.user_id) if ctx.user_id else None,
        server_generation=snapshot.server_generation,
    )

    if retained_server and get_mcp_tools_generation() != snapshot.server_generation:
        retained_server, server_reason = [], REASON_SERVER_CHANGED
    if retained_client and not _client_session_matches(ctx, snapshot):
        retained_client, client_reason = [], REASON_CLIENT_CHANGED

    loaded = {ref.get_call_name() for ref in retained_server}
    loaded |= {ref.tool_name for ref in retained_client}
    reasons = {ref.get_call_name(): server_reason for ref in selection.server_refs if server_reason}
    reasons |= {ref.tool_name: client_reason for ref in selection.client_refs if client_reason}
    _mark_results(selection, loaded, reasons)
    return loaded


def loaded_names_in_snapshot(ctx: ToolContext, snapshot: ToolCatalogSnapshot) -> set[str]:
    """Public names loaded in this conversation as the very tools the snapshot holds.

    A loaded entry from another server generation, another client session or
    another catalog version is not loaded for this request even when its name
    matches: binding would not offer it, so reporting it as loaded would tell
    the model to call a tool it does not have.
    """
    if not ctx.conversation_id:
        return set()
    state = get_deferred_tool_state()
    names: set[str] = set()
    if snapshot.server_tools and get_mcp_tools_generation() == snapshot.server_generation:
        current = {
            (tool.get_call_name(), tool.tool_name, tool.server_name)
            for tool in snapshot.server_tools
        }
        names |= {
            ref.get_call_name()
            for ref in state.get_loaded(ctx.conversation_id, ctx.agent_key)
            if (ref.get_call_name(), ref.tool_name, ref.server_name) in current
        }
    if snapshot.client_tools and ctx.device_id and _client_session_matches(ctx, snapshot):
        current_clients = {
            (tool.tool_name, tool.tool_instance_id, tool.catalog_version)
            for tool in snapshot.client_tools
        }
        names |= {
            entry.tool_name
            for entry in state.get_loaded_client_tools(
                ctx.conversation_id,
                ctx.agent_key,
                device_id=str(ctx.device_id),
                session_id=snapshot.client_session_id,
                user_id=str(ctx.user_id) if ctx.user_id else None,
            )
            if (entry.tool_name, entry.tool_instance_id, entry.catalog_version) in current_clients
        }
    return names


def _public_names(selection: Selection) -> list[str]:
    return [result["tool_name"] for result in selection.results]
