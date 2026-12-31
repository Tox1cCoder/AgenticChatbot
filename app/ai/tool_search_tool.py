"""
Tool Search Tool - Claude-style deferred MCP tool discovery.

This module provides unified tool search across BOTH server-side MCP tools
AND client device tools. The search behavior is consistent regardless of
tool origin - the only difference is the tool list available on each device.

Modes:
- inventory: no query and no server — server summaries, nothing loaded
- per_server_inventory: one server's tools, nothing loaded
- discovery: ranked results; the first eligible ones load through the shared
  loader in ``tool_selection``
- select: exact names load through the same loader, independent of ranking
"""

import json
import logging
import time
from dataclasses import dataclass
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field, model_validator

from ..core.config import settings
from .client_tool_catalog import get_client_tool_catalog
from .mcp_registry import get_global_mcp_manager
from .mcp_tool_catalog import get_tool_catalog
from .tool_context import ToolContext, get_tool_context
from .tool_scope import is_client_only_scope
from .tool_search_profiles import infer_query_intent
from .tool_search_scoring import ToolSearchScore, build_query_tokens, rank_tool_candidates
from .tool_selection import (
    RAW_WEB_TOOL_NAMES,
    REASON_CLIENT_CHANGED,
    REASON_NO_CLIENT_SESSION,
    REASON_SERVER_CHANGED,
    Selection,
    ToolCatalogSnapshot,
    ToolLoadingPolicy,
    acquire_tool_catalog_snapshot,
    load_selection,
    loaded_names_in_snapshot,
    loading_policy,
    resolve_selection,
    server_tool_allowed,
    server_tool_excluded,
    snapshot_from_catalogs,
    visible_client_tools,
    visible_server_tools,
)

logger = logging.getLogger(__name__)
_ALLOWLIST_UNSET = object()

_ARG_HINTS_MAX_CHARS = 160


def _compact_arg_hints(value: Any) -> str:
    normalized = " ".join(str(value or "").split())
    if len(normalized) <= _ARG_HINTS_MAX_CHARS:
        return normalized
    return normalized[: _ARG_HINTS_MAX_CHARS - 3] + "..."


def _serialize_tool_search_output(result: dict[str, Any]) -> str:
    payload = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    logger.debug(
        "tool_search output: mode=%s response_bytes=%d results=%d loaded=%s next_action=%s",
        result.get("mode", "discovery"),
        len(payload.encode("utf-8")),
        len(result.get("results") or []),
        sum(bool(item.get("is_loaded")) for item in result.get("results", [])),
        result.get("next_action"),
    )
    return payload


def _build_tool_search_output(
    results: list[dict[str, Any]],
    *,
    mode: str = "discovery",
    inventory: list[dict[str, Any]] | None = None,
    resolved_server_name: str | None = None,
    more_available: bool = False,
    unavailable_sources: list[str] | None = None,
) -> dict[str, Any]:
    """Build one compact contract for discovery, inventory, and catalog failures."""
    if mode == "inventory":
        output: dict[str, Any] = {"mode": mode, "inventory": inventory or []}
        next_action = "inspect_inventory"
    else:
        output = {"results": results}
        next_action = (
            "call_a_loaded_tool" if any(r["is_loaded"] for r in results) else "refine_search"
        )
        if mode == "per_server_inventory":
            output["mode"] = mode
            next_action = "inspect_inventory"

    if resolved_server_name:
        output["resolved_server_name"] = resolved_server_name
    if more_available:
        output["more_available"] = True
    if unavailable_sources:
        output["unavailable_sources"] = unavailable_sources
        output["guidance"] = (
            "Check the unavailable integration connection. Rewording the query will not "
            "restore its catalog; use suitable results from available sources if present."
        )
        if not results and not inventory:
            output["error"] = "catalog_unavailable"
        if not inventory and not any(r["is_loaded"] for r in results):
            next_action = "report_unavailable"
    output["next_action"] = next_action
    return output


def _search_results_refer_to_same_capability(
    public_a: dict[str, Any],
    internal_a: dict[str, Any],
    public_b: dict[str, Any],
    internal_b: dict[str, Any],
) -> bool:
    """
    Return True when two search results represent the same underlying tool.

    Uses `call_name` (the invokable alias) for deduplication when available,
    falling back to `tool_name`. Ambiguous same-name tools from different
    servers get distinct call_names (e.g. tavily__search vs brave__search),
    so they are NOT collapsed.

    A client-side tool and a server-side tool may refer to the same underlying
    MCP capability even though the client version has a `client__...` prefix.
    In that case we detect duplicates via the shared qualified tool id.
    """
    call_name_a = internal_a.get("call_name") or public_a.get("tool_name")
    call_name_b = internal_b.get("call_name") or public_b.get("tool_name")
    if call_name_a == call_name_b:
        return True

    if bool(internal_a.get("is_client_tool")) == bool(internal_b.get("is_client_tool")):
        return False

    qualified_a = str(internal_a.get("qualified_tool_id") or "").strip().lower()
    qualified_b = str(internal_b.get("qualified_tool_id") or "").strip().lower()
    return bool(qualified_a and qualified_b and qualified_a == qualified_b)


def _prefer_search_result_candidate(
    candidate_internal: dict[str, Any],
    existing_internal: dict[str, Any],
) -> bool:
    """
    Decide whether a duplicate candidate should replace the existing result.

    When the same underlying capability exists both on the connected client
    device and on the server, prefer the client-scoped variant so agents are
    nudged toward interacting with the user's actual device when available.
    """
    candidate_is_client = bool(candidate_internal.get("is_client_tool"))
    existing_is_client = bool(existing_internal.get("is_client_tool"))
    return candidate_is_client and not existing_is_client


class ToolSearchInput(BaseModel):
    """Input schema for the tool_search tool."""

    query: str | None = Field(
        default=None,
        description=(
            "Describe the job, target, and environment in natural language. "
            "Prefer specific phrases like 'read local text file', "
            "'run shell command', or 'web search current news'. "
            "Leave empty to list all available servers, or combine an empty query "
            "with server_name to browse one server's tools."
        ),
    )
    top_k: int | None = Field(
        default=None,
        description=(
            "Maximum number of tools to return. Defaults to 3. "
            "Use a larger value to see more options."
        ),
    )
    server_name: str | None = Field(
        default=None,
        description=(
            "Hard-scope results to a specific MCP server. "
            "Use this when the user explicitly names an integration and you want "
            "to inspect or search only that server's tools. Use the exact "
            "server_name returned by inventory results; do not guess variants."
        ),
    )
    select: list[str] | None = Field(
        default=None,
        description=(
            "Exact tool names to load, e.g. a name returned by an earlier search or "
            "named by an activated skill. Use it alone: not with query or server_name."
        ),
    )

    @model_validator(mode="after")
    def _one_way_of_asking(self) -> "ToolSearchInput":
        """Refuse a request for two things at once. Fields left empty ask for nothing."""
        searching = any(value and value.strip() for value in (self.query, self.server_name))
        if self.select and searching:
            raise ValueError(
                "select loads exact tool names and cannot be combined with query or "
                "server_name; make two calls"
            )
        if self.select and not all(name.strip() for name in self.select):
            raise ValueError("select tool names must not be blank")
        if searching and self.select is not None:
            self.select = None
        return self


class ToolSearchResult(BaseModel):
    """Individual tool result from search or selection."""

    tool_name: str = Field(description="The exact name to use when calling this tool")
    description: str = Field(description="Compact purpose of the tool")
    arg_hints: str = Field(description="Summary of arguments (* = required)")
    is_loaded: bool = Field(
        default=False, description="True when this tool is loaded and callable in this session"
    )
    confidence: str | None = Field(
        default=None, description="Discovery ranking diagnostic: high, medium, or low"
    )
    match_reasons: list[str] = Field(
        default_factory=list, description="Discovery diagnostic: why this tool matched"
    )
    unavailable_reason: str | None = Field(
        default=None, description="Why a selected tool could not be loaded"
    )


class ToolSearchOutput(BaseModel):
    """Output schema for the tool_search tool."""

    query: str | None = Field(default=None, description="The search query used")
    mode: str = Field(
        default="discovery", description="discovery, inventory, per_server_inventory, or select"
    )
    resolved_server_name: str | None = Field(
        default=None,
        description="Canonical server name tool_search resolved for a named integration.",
    )
    inventory: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Server summaries in inventory mode: server_name, description, tool_count.",
    )
    results: list[ToolSearchResult] = Field(
        default_factory=list, description="Matching or selected tools"
    )
    not_found: list[str] = Field(
        default_factory=list, description="Select mode: names not available in this scope"
    )
    ambiguous: dict[str, list[str]] = Field(
        default_factory=dict, description="Select mode: raw names matching several tools"
    )
    excluded: list[str] = Field(
        default_factory=list, description="Select mode: names intentionally not offered here"
    )
    next_action: str = Field(
        description="call_a_loaded_tool, refine_search, inspect_inventory, or report_unavailable"
    )
    unavailable_sources: list[str] = Field(default_factory=list)
    debug_scores: list[dict[str, Any]] | None = None
    loaded_count: int = Field(
        default=0, description="Distinct returned results that are loaded now"
    )
    more_available: bool = Field(
        default=False, description="True if more results exist beyond the returned list"
    )
    error: str | None = Field(default=None, description="Why a request was rejected")
    guidance: str | None = Field(default=None, description="What to do next")


# ---------------------------------------------------------------------------
# Request policy
# ---------------------------------------------------------------------------


def _factory_policy(
    *,
    allowlist: list[str] | None,
    server_allowlist: list[str] | None | object,
    client_allowlist: list[str] | None | object,
    excluded_tool_names: set[str] | frozenset[str] | None,
    allow_raw_web_tools: bool,
) -> ToolLoadingPolicy:
    """The loading policy a tool_search factory's arguments describe.

    The shared ``allowlist`` keeps its configuration meaning, where an empty
    list is "no restriction"; an explicit per-origin list is exact, so an empty
    one admits nothing from that origin.
    """
    shared = list(allowlist) if allowlist else None
    return loading_policy(
        server_allowlist=shared if server_allowlist is _ALLOWLIST_UNSET else server_allowlist,
        client_allowlist=shared if client_allowlist is _ALLOWLIST_UNSET else client_allowlist,
        excluded_tool_names=excluded_tool_names,
        allow_raw_web_tools=allow_raw_web_tools,
    )


# ---------------------------------------------------------------------------
# Select mode
# ---------------------------------------------------------------------------


def _normalize_select(select: list[str]) -> tuple[list[str], str | None]:
    """Validated, deduplicated names in input order, or a request error."""
    limit = settings.mcp_tool_search_max_select
    if limit <= 0:
        return [], "explicit tool selection is disabled"
    if not select:
        return [], "select must contain at least one tool name"
    names = list(dict.fromkeys(name.strip() for name in select))
    if len(names) > limit:
        return [], f"select accepts at most {limit} distinct tool names"
    return names, None


_UNAVAILABLE_GUIDANCE = {
    REASON_CLIENT_CHANGED: (
        "The connected device's tools changed while loading; ask the user to resend "
        "the request so the refreshed tools are used."
    ),
    REASON_NO_CLIENT_SESSION: "No client device is connected to this chat session.",
    REASON_SERVER_CHANGED: "Server tools were reloaded; select the tool again.",
}


def _selection_guidance(selection: Selection) -> str | None:
    parts: list[str] = []
    if selection.not_found:
        parts.append(
            "Names in not_found are not available in this scope; do not retry variants "
            "of them. Use tool_search(query=...) to discover available tools."
        )
    if selection.ambiguous:
        parts.append("Names in ambiguous match several tools; select one exact listed name.")
    if selection.excluded:
        parts.append(
            "Names in excluded are intentionally not offered here. Use the bound product "
            "tools instead (web_search and web_open for web content), or hand off."
        )
    reasons = {result.get("unavailable_reason") for result in selection.results}
    parts.extend(text for reason, text in _UNAVAILABLE_GUIDANCE.items() if reason in reasons)
    return " ".join(parts) or None


def _next_action(results: list[dict[str, Any]]) -> tuple[int, str]:
    """``(loaded_count, next_action)`` for discovery and select responses."""
    loaded_count = len({result["tool_name"] for result in results if result.get("is_loaded")})
    return loaded_count, "call_a_loaded_tool" if loaded_count else "refine_search"


def _selection_response(
    selection: Selection | None = None,
    *,
    error: str | None = None,
) -> dict[str, Any]:
    selection = selection or Selection()
    results = [] if error else selection.results
    loaded_count, next_action = _next_action(results)
    response: dict[str, Any] = {
        "mode": "select",
        "results": results,
        "not_found": selection.not_found,
        "ambiguous": selection.ambiguous,
        "excluded": selection.excluded,
        "loaded_count": loaded_count,
        "next_action": next_action,
    }
    if error:
        response["error"] = error
    guidance = _selection_guidance(selection)
    if guidance:
        response["guidance"] = guidance
    return response


async def _execute_selection(
    select: list[str],
    *,
    policy: ToolLoadingPolicy,
) -> dict[str, Any]:
    """Load exact names through the shared loader, independent of ranking.

    Request errors are reported before any catalog read, and neither request
    nor capacity errors change loaded state.
    """
    names, error = _normalize_select(select)
    if error:
        return _selection_response(error=error)
    ctx = get_tool_context()
    if not ctx.conversation_id:
        return _selection_response(error="tool loading needs a conversation; nothing was loaded")

    snapshot = await acquire_tool_catalog_snapshot(ctx=ctx, policy=policy)
    selection = resolve_selection(names, snapshot=snapshot, policy=policy)
    try:
        await load_selection(selection, snapshot=snapshot, ctx=ctx, policy=policy)
    except ValueError as exc:
        return _selection_response(selection, error=str(exc))
    return _selection_response(selection)


# ---------------------------------------------------------------------------
# Search request: catalogs, server scope and mode
# ---------------------------------------------------------------------------


@dataclass
class _SearchCatalogs:
    server: Any | None
    client: Any | None
    snapshot: ToolCatalogSnapshot
    unavailable: list[str]


@dataclass
class _SearchRequest:
    query: str | None
    top_k: int
    mode: str
    scoped: bool = False
    server_scope: str | None = None
    client_scope: str | None = None

    @property
    def resolved_server_name(self) -> str | None:
        return self.server_scope or self.client_scope


async def _read_catalogs(ctx: ToolContext, policy: ToolLoadingPolicy) -> _SearchCatalogs:
    """The live catalogs this request may read, and their authorized snapshot."""
    server_catalog = None
    unavailable = []
    if policy.server_allowlist != () and not is_client_only_scope(
        device_id=ctx.device_id, tool_scope=ctx.tool_scope
    ):
        try:
            server_catalog = await get_tool_catalog(await get_global_mcp_manager())
        except Exception as exc:
            unavailable.append("server")
            logger.error("Failed to get server tool catalog: %s", exc)
    client_catalog = None
    if policy.client_allowlist != () and ctx.device_id and ctx.user_id:
        try:
            client_catalog = get_client_tool_catalog(str(ctx.device_id), str(ctx.user_id))
            if not getattr(client_catalog, "session_id", None):
                unavailable.append("client")
        except Exception as exc:
            unavailable.append("client")
            logger.warning("Failed to read client tool catalog: %s", exc)
    snapshot = snapshot_from_catalogs(
        server_catalog=server_catalog, client_catalog=client_catalog, policy=policy
    )
    return _SearchCatalogs(
        server=server_catalog, client=client_catalog, snapshot=snapshot, unavailable=unavailable
    )


def _bounded_top_k(top_k: int | None, *, inventory: bool) -> int:
    if inventory:
        default, maximum = (
            settings.mcp_tool_search_inventory_default_top_k,
            settings.mcp_tool_search_inventory_max_top_k,
        )
    else:
        default, maximum = (
            settings.mcp_tool_search_default_top_k,
            settings.mcp_tool_search_max_top_k,
        )
    return max(1, min(top_k if top_k is not None else default, maximum))


def _visible_server_scope(catalog: Any | None, name: str, visible: set[str]) -> str | None:
    """A catalog's resolution of ``name``, kept only when it names a visible server.

    Resolution runs on the live catalog; checking the answer against visible
    servers keeps a forbidden server's name out of the response.
    """
    resolve = getattr(catalog, "resolve_server_name", None)
    if resolve is None:
        return None
    try:
        resolved = resolve(name)
    except Exception as exc:
        logger.debug("Server name resolution failed for %r: %s", name, exc)
        return None
    return resolved if resolved in visible else None


def _plan_request(
    *,
    query: str | None,
    top_k: int | None,
    server_name: str | None,
    catalogs: _SearchCatalogs,
    policy: ToolLoadingPolicy,
) -> _SearchRequest:
    """Normalize the query, resolve any server scope, and choose the mode."""
    query = query.strip() if query and query.strip() else None
    server_name = server_name.strip() if server_name and server_name.strip() else None
    servers = {tool.server_name for tool in visible_server_tools(catalogs.snapshot, policy)}
    clients = {tool.server_name for tool in visible_client_tools(catalogs.snapshot, policy)}
    offline = getattr(catalogs.server, "unavailable_server_names", lambda: ())()
    for name in offline:
        if policy.server_allowlist is None or any(
            entry == name or entry.startswith(f"{name}::") for entry in policy.server_allowlist
        ):
            servers.add(name)

    request = _SearchRequest(query=query, top_k=0, mode="discovery")
    if server_name:
        request.scoped = True
        request.server_scope = _visible_server_scope(catalogs.server, server_name, servers)
        request.client_scope = _visible_server_scope(catalogs.client, server_name, clients)
    elif query:
        inferred = _visible_server_scope(catalogs.server, query, servers)
        if inferred:
            request.scoped = True
            request.server_scope = inferred
            request.client_scope = _visible_server_scope(catalogs.client, inferred, clients)
            if len(build_query_tokens(query)[1]) <= 1:
                request.query = None

    if request.query is None:
        request.mode = "per_server_inventory" if request.scoped else "inventory"
    request.top_k = _bounded_top_k(top_k, inventory=request.query is None)
    return request


def _scoped_tools(
    request: _SearchRequest, snapshot: ToolCatalogSnapshot, policy: ToolLoadingPolicy
) -> tuple[list[Any], list[Any]]:
    servers = visible_server_tools(snapshot, policy)
    clients = visible_client_tools(snapshot, policy)
    if request.scoped:
        servers = [tool for tool in servers if tool.server_name == request.server_scope]
        clients = [tool for tool in clients if tool.server_name == request.client_scope]
    return servers, clients


# ---------------------------------------------------------------------------
# Inventory modes: never load
# ---------------------------------------------------------------------------


def _inventory_response(
    request: _SearchRequest,
    catalogs: _SearchCatalogs,
    policy: ToolLoadingPolicy,
    ctx: ToolContext,
) -> dict[str, Any]:
    """Server summaries counted from visible tools only."""
    client_only = is_client_only_scope(device_id=ctx.device_id, tool_scope=ctx.tool_scope)
    if "server" in catalogs.unavailable and not visible_server_tools(catalogs.snapshot, policy):
        client_only = True
    tools = (
        visible_client_tools(catalogs.snapshot, policy)
        if client_only
        else visible_server_tools(catalogs.snapshot, policy)
    )
    by_server: dict[str, list[Any]] = {}
    for descriptor in tools:
        by_server.setdefault(descriptor.server_name, []).append(descriptor)

    describe = getattr(catalogs.server, "server_description", None)
    inventory = []
    for server_name in sorted(by_server):
        description = ""
        if not client_only:
            description = (describe(server_name) if describe else "") or "Tools: " + ", ".join(
                descriptor.tool_name for descriptor in by_server[server_name][:3]
            )
        inventory.append(
            {
                "server_name": server_name,
                "description": description,
                "tool_count": len(by_server[server_name]),
            }
        )
    return {
        "query": None,
        "mode": "inventory",
        "resolved_server_name": request.resolved_server_name,
        "inventory": inventory,
        "results": [],
        "next_action": "inspect_inventory",
        "loaded_count": 0,
        "more_available": False,
    }


def _per_server_inventory_response(
    request: _SearchRequest,
    catalogs: _SearchCatalogs,
    policy: ToolLoadingPolicy,
    ctx: ToolContext,
) -> dict[str, Any]:
    """One server's tools in catalog order, marking those already loaded."""
    servers, clients = _scoped_tools(request, catalogs.snapshot, policy)
    descriptors = [*servers, *clients]
    loaded = loaded_names_in_snapshot(ctx, catalogs.snapshot)
    results = []
    for descriptor in descriptors[: request.top_k]:
        public = descriptor.to_search_result()
        public["arg_hints"] = _compact_arg_hints(public.get("arg_hints"))
        public["is_loaded"] = public["tool_name"] in loaded
        results.append(public)
    response = {
        "query": None,
        "mode": "per_server_inventory",
        "results": results,
        "next_action": "inspect_inventory",
        "loaded_count": _next_action(results)[0],
        "more_available": len(descriptors) > request.top_k,
    }
    if request.resolved_server_name:
        response["resolved_server_name"] = request.resolved_server_name
    return response


# ---------------------------------------------------------------------------
# Discovery: rank visible tools, load the first eligible ones
# ---------------------------------------------------------------------------


def _public_result_from_scored(item: ToolSearchScore) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build (public, internal) dicts from a ToolSearchScore.

    The public dict uses the compact capability purpose (not a truncated raw MCP
    prompt). The
    internal dict carries the numeric score for debug output and the capability
    profile for discovery routing.
    """
    public = item.tool.to_search_result()
    public["description"] = item.profile.purpose[: settings.mcp_tool_search_description_max_chars]
    public["arg_hints"] = _compact_arg_hints(public.get("arg_hints"))

    internal = item.tool._to_internal_result()
    internal["_score"] = float(item.score)
    internal["_confidence"] = item.confidence
    internal["_match_reasons"] = list(item.match_reasons)
    internal["_capabilities"] = sorted(item.profile.capabilities)
    return public, internal


_EXTERNAL_ACTION_TOOL_CAPABILITIES = {"external_open", "shell_exec"}


def _prioritize_external_action_results(
    chosen_results: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    query: str | None,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """For an external-open query, rank client actions first and hold server ones back.

    A server opener or shell would act on the server host rather than the
    user's machine, so discovery does not load it; deliberate selection still
    can. This is a routing preference, not an authorization boundary.
    """
    intent = infer_query_intent(query)
    if "external_open" not in intent.capabilities:
        return chosen_results

    client_actions: list[tuple[dict[str, Any], dict[str, Any]]] = []
    remaining: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for public, internal in chosen_results:
        is_action_tool = bool(
            set(internal.get("_capabilities") or []) & _EXTERNAL_ACTION_TOOL_CAPABILITIES
        )
        if is_action_tool and internal.get("is_client_tool"):
            client_actions.append((public, internal))
            continue
        if is_action_tool:
            internal["_discovery_blocked"] = True
        remaining.append((public, internal))
    return [*client_actions, *remaining]


def _merge_search_results(
    server_results: list[ToolSearchScore],
    client_results: list[ToolSearchScore],
    query: str | None,
    top_k: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Merge ranked server and client results.

    Results are interleaved by score (server first on a tie), duplicate
    capabilities collapse onto the client variant, and the list is truncated to
    ``top_k``. Returns ``(public_results, internal_results)``.
    """
    merged = [
        (float(item.score), source, *_public_result_from_scored(item))
        for source, results in ((0, server_results), (1, client_results))
        for item in results
    ]
    merged.sort(key=lambda entry: (-entry[0], entry[1]))

    chosen: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for _, _, public, internal in merged:
        duplicate = next(
            (
                index
                for index, (existing_public, existing_internal) in enumerate(chosen)
                if _search_results_refer_to_same_capability(
                    public, internal, existing_public, existing_internal
                )
            ),
            None,
        )
        if duplicate is None:
            chosen.append((public, internal))
        elif _prefer_search_result_candidate(internal, chosen[duplicate][1]):
            chosen[duplicate] = (public, internal)

    chosen = _prioritize_external_action_results(chosen, query=query)[:top_k]
    return [public for public, _ in chosen], [internal for _, internal in chosen]


def _autoload_names(
    public_results: list[dict[str, Any]], internal_results: list[dict[str, Any]]
) -> list[str]:
    """The first eligible returned results, within the autoload count and each pool."""
    limit = settings.mcp_tool_search_autoload_top_k
    capacity = settings.mcp_tool_search_max_loaded_tools_per_conversation
    per_origin = {True: 0, False: 0}
    names: list[str] = []
    for public, internal in zip(public_results, internal_results, strict=True):
        if len(names) >= limit:
            break
        is_client = bool(internal.get("is_client_tool"))
        if internal.get("_discovery_blocked") or per_origin[is_client] >= capacity:
            continue
        per_origin[is_client] += 1
        names.append(public["tool_name"])
    return names


async def _load_discovered(
    names: list[str],
    *,
    snapshot: ToolCatalogSnapshot,
    policy: ToolLoadingPolicy,
    ctx: ToolContext,
) -> set[str]:
    if not names:
        return set()
    selection = resolve_selection(names, snapshot=snapshot, policy=policy)
    try:
        return await load_selection(selection, snapshot=snapshot, ctx=ctx, policy=policy)
    except ValueError as exc:
        logger.warning("tool_search could not load discovered tools: %s", exc)
        return set()


def _hides_raw_web_match(
    request: _SearchRequest, snapshot: ToolCatalogSnapshot, policy: ToolLoadingPolicy
) -> bool:
    """Whether an excluded raw web provider would have matched this query."""
    if policy.allow_raw_web_tools or not request.query:
        return False
    hidden = [
        tool
        for tool in snapshot.server_tools
        if tool.tool_name in RAW_WEB_TOOL_NAMES
        and server_tool_allowed(tool, policy)
        and server_tool_excluded(tool, policy)
        and (not request.scoped or tool.server_name == request.server_scope)
    ]
    return bool(
        rank_tool_candidates(
            query=request.query,
            candidates=hidden,
            min_relevance_score=settings.mcp_tool_search_min_relevance_score,
        )
    )


_RAW_WEB_GUIDANCE = (
    "Raw web providers are intentionally hidden from discovery; refining this query "
    "will not expose them. Use web_search directly for web and image search and "
    "web_open for page content if those tools are bound. Otherwise, hand off to a "
    "web-capable agent."
)
_SERVER_HOST_GUIDANCE = (
    "Results not loaded here would run on the server host, not on the user's device. "
    "Select one with tool_search(select=[...]) only when running it on the server is "
    "what the user wants."
)


def _discovery_guidance(
    internal_results: list[dict[str, Any]],
    *,
    hides_raw_web: bool,
) -> str | None:
    parts = []
    if hides_raw_web:
        parts.append(_RAW_WEB_GUIDANCE)
    if any(internal.get("_discovery_blocked") for internal in internal_results):
        parts.append(_SERVER_HOST_GUIDANCE)
    return " ".join(parts) or None


async def _discovery_response(
    request: _SearchRequest,
    catalogs: _SearchCatalogs,
    policy: ToolLoadingPolicy,
    ctx: ToolContext,
) -> dict[str, Any]:
    """Rank visible tools, then load the first eligible results in one batch."""
    servers, clients = _scoped_tools(request, catalogs.snapshot, policy)
    floor = settings.mcp_tool_search_min_relevance_score
    public, internal = _merge_search_results(
        server_results=rank_tool_candidates(
            query=request.query, candidates=servers, min_relevance_score=floor
        ),
        client_results=rank_tool_candidates(
            query=request.query, candidates=clients, min_relevance_score=floor
        ),
        query=request.query,
        top_k=request.top_k + 1,
    )
    truncated = len(public) > request.top_k
    public, internal = public[: request.top_k], internal[: request.top_k]

    loaded = await _load_discovered(
        _autoload_names(public, internal), snapshot=catalogs.snapshot, policy=policy, ctx=ctx
    )
    loaded |= loaded_names_in_snapshot(ctx, catalogs.snapshot)
    for result in public:
        result["is_loaded"] = result["tool_name"] in loaded

    loaded_count, next_action = _next_action(public)
    response: dict[str, Any] = {
        "query": request.query,
        "mode": "discovery",
        "results": public,
        "next_action": next_action,
        "loaded_count": loaded_count,
        "more_available": truncated,
    }
    if request.resolved_server_name:
        response["resolved_server_name"] = request.resolved_server_name
    guidance = _discovery_guidance(
        internal, hides_raw_web=_hides_raw_web_match(request, catalogs.snapshot, policy)
    )
    if guidance:
        response["guidance"] = guidance
    if settings.mcp_tool_search_debug_scores:
        response["debug_scores"] = [
            {
                "tool_name": item_public["tool_name"],
                "score": item_internal["_score"],
                "confidence": item_internal["_confidence"],
                "reasons": item_internal["_match_reasons"],
            }
            for item_public, item_internal in zip(public, internal, strict=True)
        ]
    return response


async def _execute_tool_search(
    *,
    query: str | None = None,
    top_k: int | None = None,
    server_name: str | None = None,
    select: list[str] | None = None,
    allowlist: list[str] | None = None,
    server_allowlist: list[str] | None | object = _ALLOWLIST_UNSET,
    client_allowlist: list[str] | None | object = _ALLOWLIST_UNSET,
    excluded_tool_names: set[str] | frozenset[str] | None = None,
    allow_raw_web_tools: bool = False,
) -> dict[str, Any]:
    """Run one tool_search request: select, inventory, or discovery.

    ``allowlist`` applies to both origins with its configuration meaning
    (empty is unrestricted); ``server_allowlist``/``client_allowlist`` are exact,
    so an empty one admits nothing from that origin.
    """
    policy = _factory_policy(
        allowlist=allowlist,
        server_allowlist=server_allowlist,
        client_allowlist=client_allowlist,
        excluded_tool_names=excluded_tool_names,
        allow_raw_web_tools=allow_raw_web_tools,
    )
    if select is not None:
        return await _execute_selection(select, policy=policy)

    start_time = time.time()
    ctx = get_tool_context()
    catalogs = await _read_catalogs(ctx, policy)
    request = _plan_request(
        query=query, top_k=top_k, server_name=server_name, catalogs=catalogs, policy=policy
    )
    unavailable = catalogs.unavailable
    check = getattr(catalogs.server, "has_unavailable_servers", None)
    if check and check(
        server_name=server_name or request.resolved_server_name,
        allowlist=list(policy.server_allowlist or ()),
    ):
        unavailable.insert(0, "server")
    handlers = {
        "inventory": _inventory_response,
        "per_server_inventory": _per_server_inventory_response,
    }
    if request.mode in handlers:
        result = handlers[request.mode](request, catalogs, policy, ctx)
    else:
        result = await _discovery_response(request, catalogs, policy, ctx)

    if settings.mcp_tool_search_log_queries:
        logger.info(
            "tool_search: mode=%s query=%r top_k=%d server=%s results=%d loaded=%d "
            "latency=%.1fms conversation=%s agent=%s",
            result["mode"],
            request.query,
            request.top_k,
            request.resolved_server_name,
            len(result.get("results") or []),
            result.get("loaded_count", 0),
            (time.time() - start_time) * 1000,
            ctx.conversation_id,
            ctx.agent_key,
        )
    output = _build_tool_search_output(
        result["results"],
        mode=request.mode,
        inventory=result.get("inventory"),
        resolved_server_name=request.resolved_server_name,
        more_available=result["more_available"],
        unavailable_sources=unavailable,
    )
    if result.get("guidance"):
        output["guidance"] = " ".join(filter(None, [output.get("guidance"), result["guidance"]]))
    if "debug_scores" in result:
        output["debug_scores"] = result["debug_scores"]
    return output


@tool(args_schema=ToolSearchInput)
async def tool_search(
    query: str | None = None,
    top_k: int | None = None,
    server_name: str | None = None,
    select: list[str] | None = None,
) -> str:
    """
    Search for available tools to accomplish a task.

    Use this tool to discover what tools are available before attempting to
    call them. This is most useful when the exact tool is unclear, when
    several tools might fit, or when you need a capability that is not
    already obvious from the bound tool list.

    When deferred MCP loading is enabled, do not guess tool names first.
    Use tool_search with a specific query to find and load the tool you need,
    then call the discovered tool by name.
    If a suitable specialized tool is already bound, use it directly.
    Use tool_search when the needed capability is missing, ambiguous,
    or not currently bound.

    For named integrations:
    - If you do not yet know the exact server identifier, call tool_search()
      first and inspect the enabled servers and their descriptions
    - Then call tool_search(server_name="...") to browse that server's tools
    - Use the exact server_name returned by tool_search(); do not invent or
      modify server identifiers
    - For a specific task inside that integration, use
      tool_search(query="...", server_name="...")
    - If the scoped search returns no suitable tool, retry with an unscoped
      capability query rather than guessing

    After searching:
    - Results with is_loaded: true are available in this session. Pick the one
      that fits and call it.
    - Browsing (no query, or only server_name) lists tools without loading them.
    - Load a known tool with tool_search(select=["exact_tool_name"]).
    - Refine the query when no loaded result fits.
    - If resolved_server_name is present, reuse that exact server_name in later calls

    Examples:
    - Search for web tools: tool_search(query="search the web")
    - Search for local file tools: tool_search(query="read local text file")
    - Search for computer interaction tools: tool_search(query="run shell command")
    - List all servers: tool_search()
    - Browse one integration's tools: tool_search(server_name="target_server")
    - Search within one integration: tool_search(query="specific task", server_name="target_server")
    - Load a known tool by exact name: tool_search(select=["exact_tool_name"])
    """
    result = await _execute_tool_search(
        query=query,
        top_k=top_k,
        server_name=server_name,
        select=select,
    )
    return _serialize_tool_search_output(result)


def create_tool_search_tool(
    allowlist: list[str] | None = None,
    *,
    server_allowlist: list[str] | None | object = _ALLOWLIST_UNSET,
    client_allowlist: list[str] | None | object = _ALLOWLIST_UNSET,
    excluded_tool_names: set[str] | frozenset[str] | None = None,
    allow_raw_web_tools: bool = False,
):
    """
    Create a tool_search tool with a specific allowlist baked in.

    This is used to create per-agent versions of tool_search that
    respect the agent's tool allowlist.

    Args:
        allowlist: List of allowed tool names or server names; empty is unrestricted
        server_allowlist: Optional server-only allowlist; ``None`` allows all
        client_allowlist: Optional client-only allowlist; ``None`` allows all
        allow_raw_web_tools: Server-side diagnostic opt-in that keeps the raw web
            providers selectable. Never a model input.

    Returns:
        A LangChain tool configured for tool search
    """

    @tool("tool_search", args_schema=ToolSearchInput)
    async def tool_search_impl(
        query: str | None = None,
        top_k: int | None = None,
        server_name: str | None = None,
        select: list[str] | None = None,
    ) -> str:
        """
        Search for available tools to accomplish a task.

        Use this tool to discover what tools are available before attempting to
        call them. This is most useful when the exact tool is unclear, when
        several tools might fit, or when you need a capability that is not
        already obvious from the bound tool list.

        When deferred MCP loading is enabled, do not guess tool names first.
        Use tool_search with a specific query to find and load the tool you need,
        then call the discovered tool by name.
        If a suitable specialized tool is already bound, use it directly.
        Use tool_search when the needed capability is missing, ambiguous,
        or not currently bound.

        For named integrations, identify the exact server first with
        tool_search(), then inspect that server with tool_search(server_name="...")
        before narrowing to tool_search(query="...", server_name="...").
        Use the exact server_name returned by tool_search(); do not invent
        variants.
        If the scoped search has no suitable tool, retry with an unscoped query.

        Results with is_loaded: true are available in this session. Pick the one
        that fits and call it. Browsing lists tools without loading them. Load a
        known tool with tool_search(select=["exact_tool_name"]). Refine the query
        when no loaded result fits. If resolved_server_name is present, reuse that
        exact server_name in later calls.
        """
        result = await _execute_tool_search(
            query=query,
            top_k=top_k,
            server_name=server_name,
            allowlist=allowlist,
            server_allowlist=server_allowlist,
            client_allowlist=client_allowlist,
            excluded_tool_names=excluded_tool_names,
            select=select,
            allow_raw_web_tools=allow_raw_web_tools,
        )
        return _serialize_tool_search_output(result)

    return tool_search_impl


def create_tool_search_tool_for_custom_agent(spec: Any):
    """Restricted tool_search for a custom agent.

    Discovery includes the backend MCP server catalog and only the exact client
    tool instances selected by the agent, so sidecar-local tools from another
    session cannot be surfaced as substitutes.
    """
    return create_tool_search_tool(
        server_allowlist=spec.server_tool_search_allowlist(),
        client_allowlist=spec.client_tool_search_allowlist(),
    )


# Export the default tool
__all__ = [
    "tool_search",
    "create_tool_search_tool",
    "create_tool_search_tool_for_custom_agent",
    "ToolSearchInput",
    "ToolSearchOutput",
]
