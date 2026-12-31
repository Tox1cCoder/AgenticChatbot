from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from anyio import ClosedResourceError
from langgraph.errors import GraphBubbleUp
from pydantic import BaseModel, ValidationError

from ..core.config import settings
from ..core.mcp_adapter_utils import (
    InvalidToolArgumentsError,
    call_mcp_tool,
    invalid_input,
    prepare_mcp_arguments,
)
from ..core.rich_response import (
    GENERIC_IMAGE_ALT_TEXT,
    RichDisplayPolicy,
    RichItemType,
    sanitize_public_image_fields,
)
from ..services.tool_result_preview import build_tool_result_preview, describe_omissions
from ..services.widget_contract import read_widget_state
from ..services.widget_runtime import (
    WidgetClosedError,
    WidgetRecord,
    WidgetVersionConflictError,
    check_replaceable,
    get_widget_store,
)
from .answer_visual_tools import CREATE_ANSWER_VISUAL_TOOL_NAME, split_rich_item_result
from .client_runtime_tools import (
    CLIENT_TOOL_PREFIX,
    get_active_client_runtime_session,
    get_client_runtime_tools,
    get_client_tool_device_id,
    is_client_tool,
)
from .mcp_tool_catalog import TOOL_ORIGIN_SERVER_MCP
from .source_figure_tools import COMPOSE_SOURCE_FIGURE_TOOL_NAME
from .tool_error_policy import (
    FailureEffect,
    ToolErrorKind,
    ToolErrorSummary,
    build_tool_error_payloads,
    classify_tool_error,
)
from .tool_execution_policy import (
    AmbiguousToolExecutionPolicyError,
    ToolExecutionPolicy,
    ToolExecutionPolicyValidationError,
    resolve_tool_execution_policy,
    resolve_tool_identity,
    tool_policy_context,
)
from .tool_result_rendering import (
    ResultStatus,
    normalize_tool_result_for_rendering,
    read_tool_outcome,
    shorten_render,
)
from .tool_scope import is_client_only_scope
from .tool_search_tool import create_tool_search_tool
from .utils import make_json_safe, normalize_tool_call

logger = logging.getLogger(__name__)

#: The product web tools reach Tavily and Brave in-process, so none of them can
#: run against a device-only catalog. Named here rather than probed for, because
#: a stale entry silently reopens server access from a client-only request.
SERVER_ONLY_WEB_TOOL_NAMES = frozenset({"web_search", "web_open"})

# Tool names that may load additional tools dynamically
TOOL_LOADING_TOOLS = {"tool_search", "activate_skill"}
_RETRY_COMPATIBILITY_ALLOWLIST = frozenset({("internal", "internal::tool_search")})
#: Widget tools whose result carries a full widget record, and so can be
#: offered back to the model as a placeable mount. A read counts: without
#: it, "show me that widget again" had no marker to place and the model
#: answered by pasting the HTML it had just read.
_WIDGET_ARTIFACT_TOOLS = {"widget_create", "widget_update", "widget_get_state"}
_WIDGET_SESSION_BOUND_TOOLS = {"widget_create", "session_list_widgets"}
#: Widget tools addressed by a bare ``widget_id``. Nothing in the argument
#: names the conversation, so these have to be revalidated against the store
#: the way ``app/api/widgets.py`` revalidates the HTTP path.
_WIDGET_ID_SCOPED_TOOLS = {"widget_get_state", "widget_update", "widget_close"}

# Render-type values that should never produce a public tool_render candidate.
# Live-widget renders have a dedicated `widget:<id>` candidate; error/text/json
# noise is not meaningful as an inline placement and would only clutter the
# inventory.
_NON_INLINE_RENDER_TYPES = {
    "live_widget",
    "error",
    "text",
    "json",
    "subagent_dispatch",
}


def _guess_mime_from_url(url: str) -> str:
    lowered = url.lower().split("?", 1)[0]
    if lowered.endswith(".jpg") or lowered.endswith(".jpeg"):
        return "image/jpeg"
    if lowered.endswith(".webp"):
        return "image/webp"
    if lowered.endswith(".gif"):
        return "image/gif"
    return "image/png"


def _source_tool_name(tool: Any, exposed_name: str) -> str:
    try:
        return resolve_tool_identity(tool, exposed_tool_name=exposed_name).source_tool_name
    except (AmbiguousToolExecutionPolicyError, ToolExecutionPolicyValidationError):
        return exposed_name


def _extract_image_content_blocks(result: Any) -> list[dict[str, Any]]:
    """Return standard MCP image content blocks from a raw tool result."""
    safe_result = make_json_safe(result)
    if isinstance(safe_result, str):
        try:
            safe_result = json.loads(safe_result)
        except (json.JSONDecodeError, TypeError):
            return []

    if isinstance(safe_result, dict):
        content = safe_result.get("content")
        if isinstance(content, dict):
            blocks = [content]
        elif isinstance(content, list):
            blocks = content
        elif str(safe_result.get("type") or "").lower() == "image":
            blocks = [safe_result]
        else:
            blocks = []
    elif isinstance(safe_result, list):
        blocks = safe_result
    else:
        blocks = []

    return [
        block
        for block in blocks
        if isinstance(block, dict) and str(block.get("type") or "").lower() == "image"
    ]


def _image_payload_from_content_block(block: dict[str, Any]) -> dict[str, Any] | None:
    raw_url = block.get("url") or block.get("src") or block.get("image_url")
    if isinstance(raw_url, dict):
        raw_url = raw_url.get("url")
    url = str(raw_url).strip() if raw_url not in (None, "") else ""

    raw_data = block.get("data") or block.get("base64") or block.get("b64_data")
    data = str(raw_data).strip() if raw_data not in (None, "") else ""
    mime_type = str(block.get("mimeType") or block.get("mime_type") or "").strip()
    if data.startswith("data:"):
        header, separator, encoded = data.partition(",")
        if separator:
            inferred_mime = header[5:].split(";", 1)[0].strip()
            mime_type = inferred_mime or mime_type
            data = encoded

    if not url and not data:
        return None
    if not mime_type:
        mime_type = _guess_mime_from_url(url) if url else "image/png"

    payload: dict[str, Any] = {"mime_type": mime_type}
    if url:
        payload["url"] = url
    else:
        payload["data"] = data
    return payload


def build_image_candidates_from_tool_content(
    result: Any,
    *,
    tool_call_id: str | None,
    tool_name: str,
) -> list[dict[str, Any]]:
    """Promote MCP image content blocks into typed rich-image candidates.

    The normalized model text intentionally reduces image blocks to a short
    textual marker, so harvesting must happen from the original result before
    artifact render metadata redacts large inline data.
    """
    candidates: list[dict[str, Any]] = []
    candidate_id_base = tool_call_id or tool_name or "tool"
    for index, block in enumerate(_extract_image_content_blocks(result)):
        payload = _image_payload_from_content_block(block)
        if payload is None:
            continue
        description = block.get("description") or block.get("alt")
        candidates.append(
            {
                "id": f"image:tool-content:{candidate_id_base}:{index}",
                "type": RichItemType.image.value,
                "source": "tool_image",
                "display_policy": RichDisplayPolicy.inline_only.value,
                "alt_text": str(description or GENERIC_IMAGE_ALT_TEXT),
                "title": block.get("title"),
                "payload": payload,
                "provenance": {
                    "tool_call_id": tool_call_id,
                    "tool": tool_name,
                    "content_block_index": index,
                },
            }
        )
    return candidates


def extract_images_from_tool_content(result: Any) -> list[dict[str, str]]:
    """Build the legacy metadata image shape from MCP image blocks."""
    images: list[dict[str, str]] = []
    for block in _extract_image_content_blocks(result):
        payload = _image_payload_from_content_block(block)
        if payload is None:
            continue
        image: dict[str, str] = {
            "mime": str(payload["mime_type"]),
            "description": str(block.get("description") or block.get("alt") or ""),
        }
        if payload.get("url"):
            image["url"] = str(payload["url"])
        elif payload.get("data"):
            image["data"] = str(payload["data"])
        images.append(image)
    return images


def build_tool_render_candidate(
    render: dict[str, Any] | None,
    *,
    tool_call_id: str | None,
    tool_name: str,
) -> dict[str, Any] | None:
    """Build a ``tool_render`` rich-item candidate from a normalized render.

    Returns ``None`` for render types that have a dedicated rich-item channel
    (live widgets) or are not useful as an inline placement (error/text/etc.).
    """
    if not isinstance(render, dict) or not tool_call_id:
        return None
    render_type = render.get("type")
    if not isinstance(render_type, str):
        return None
    if render_type in _NON_INLINE_RENDER_TYPES:
        return None
    return {
        "id": f"tool:{tool_call_id}",
        "type": RichItemType.tool_render.value,
        "source": "tool",
        "display_policy": RichDisplayPolicy.inline_or_append.value,
        "title": render.get("title"),
        "payload": {"render": render},
        "provenance": {
            "tool_call_id": tool_call_id,
            "tool": tool_name,
        },
    }


def build_live_widget_candidate_from_tool_result(
    result: str | dict[str, Any] | None,
    *,
    tool_name: str,
) -> dict[str, Any] | None:
    """Build a public widget mount record without exposing widget state."""
    if tool_name not in _WIDGET_ARTIFACT_TOOLS or result in (None, ""):
        return None
    try:
        parsed = json.loads(result) if isinstance(result, str) else result
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict) or not parsed.get("widget_id"):
        return None

    widget_id = str(parsed["widget_id"])
    return {
        "id": f"widget:{widget_id}",
        "type": RichItemType.live_widget.value,
        "source": "widget_tool",
        "display_policy": RichDisplayPolicy.inline_or_append.value,
        "title": parsed.get("title"),
        "payload": {
            "widget_id": widget_id,
            "session_id": str(parsed.get("session_id") or ""),
            "status": str(parsed.get("status") or "active"),
            "version": int(parsed.get("version") or 1),
            "connection_endpoint": f"/widgets/{widget_id}/connection",
        },
    }


#: Server-owned tools whose output is a validated rich-item descriptor. They
#: never fall back to a generic ``tool_render`` view, with or without one.
_DESCRIPTOR_TOOLS = frozenset({CREATE_ANSWER_VISUAL_TOOL_NAME, COMPOSE_SOURCE_FIGURE_TOOL_NAME})


def is_server_descriptor_tool(tool: Any) -> bool:
    """Whether ``tool`` is this server's own descriptor tool, not a namesake.

    Trust follows the internal identity the server stamped on its tool. A
    third-party tool that merely shares the name never gets its output
    promoted to a public rich item.
    """
    metadata = getattr(tool, "metadata", None) or {}
    qualified = metadata.get("qualified_tool_id") if isinstance(metadata, dict) else None
    return any(qualified == f"internal::{name}" for name in _DESCRIPTOR_TOOLS)


def _is_internal_tool(tool: Any) -> bool:
    metadata = getattr(tool, "metadata", None)
    return isinstance(metadata, dict) and metadata.get("tool_origin") == "internal"


def build_dedicated_rich_candidate(
    result: Any,
    *,
    tool_name: str,
    descriptor: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return the record a server-owned tool publishes for its own output.

    Only tools whose output this server defines get a dedicated record; a
    third-party result is never promoted by shape alone.
    """
    if tool_name in _DESCRIPTOR_TOOLS:
        return descriptor
    return build_live_widget_candidate_from_tool_result(result, tool_name=tool_name)


def build_tool_result_rich_candidates(
    *,
    raw_result: Any,
    result_text: str,
    render: dict[str, Any] | None,
    tool_call_id: str | None,
    tool_name: str,
    include_images: bool = True,
    descriptor: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """The one candidate builder for a tool result.

    Shared by the tool-artifact path and the tool-end stream path so the two
    cannot drift. A result yields its dedicated record or the generic
    ``tool_render`` view, never both. ``descriptor`` is the validated record a
    descriptor tool split out of its result before the result became model text.
    """
    candidates: list[dict[str, Any]] = []
    if include_images:
        candidates.extend(
            build_image_candidates_from_tool_content(
                raw_result,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
            )
        )
    dedicated = build_dedicated_rich_candidate(
        result_text, tool_name=tool_name, descriptor=descriptor
    )
    if dedicated is not None:
        candidates.append(dedicated)
    if dedicated is not None or tool_name in _DESCRIPTOR_TOOLS:
        return candidates
    tool_render = build_tool_render_candidate(
        render, tool_call_id=tool_call_id, tool_name=tool_name
    )
    if tool_render is not None:
        candidates.append(tool_render)
    return candidates


def _attach_rich_candidates_to_artifact(
    artifact: dict[str, Any],
    *,
    raw_result: Any,
    result_text: str,
    render: dict[str, Any] | None,
    tool_call_id: str | None,
    tool_name: str,
    descriptor: dict[str, Any] | None = None,
) -> None:
    """Compute rich-item candidates for a tool result and attach them as
    ``artifact["_rich_item_candidates"]`` for the graph layer to lift into
    ``context["rich_item_candidates"]``.
    """
    candidates = build_tool_result_rich_candidates(
        raw_result=raw_result,
        result_text=result_text,
        render=render,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        descriptor=descriptor,
    )
    if candidates:
        artifact["_rich_item_candidates"] = candidates


def _resolve_offload_service():
    """Resolve the tool result blob service from the DI container, if configured."""

    if not getattr(settings, "tool_result_offload_enabled", False):
        return None
    try:
        from ..core.container import get_container

        # The process-wide container, not a fresh ``Container()``: instantiating
        # the declarative container rebuilds its ``Database`` singleton, so every
        # over-threshold tool result would open a new engine and connection pool.
        return get_container().tool_result_blob_service()
    except Exception as exc:
        logger.debug("Tool result offload service unavailable: %s", exc)
        return None


def _preview_output(output_text: str) -> Any:
    return build_tool_result_preview(
        output_text,
        budget_chars=settings.tool_result_offload_preview_chars,
        answer_share=settings.tool_result_offload_answer_share,
        min_result_content_chars=settings.tool_result_offload_min_result_chars,
    )


def _bound_render(render: dict[str, Any], output_text: str) -> None:
    """Keep the display record from carrying a text that is too long to pass on."""

    threshold = int(settings.tool_result_offload_threshold_chars or 0)
    if threshold > 0 and len(output_text) > threshold:
        shorten_render(render, _preview_output(output_text).text)


def _cut_unstored_output(output_text: str, reason: str) -> tuple[str, dict[str, Any]]:
    """The bounded form of an output whose full text is kept nowhere."""

    preview = _preview_output(output_text)
    notice = (
        f"[Output cut: {len(output_text)} chars, and the rest was not kept ({reason})."
        f"{describe_omissions(preview)} It cannot be read back; if something needed is "
        "missing, ask for less at once.]"
    )
    return f"{preview.text.rstrip()}\n\n{notice}", {
        "output_truncated": True,
        "truncation_reason": reason,
    }


def apply_tool_output_offload(
    *,
    output_text: str | None,
    tool_call_id: str | None,
    tool_name: str | None,
    conversation_id: str | None,
    user_id: str | None,
    offload_service: Any | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Bound a large tool output, keeping its full text in durable storage if possible.

    Returns ``(public_text, info)``. ``public_text`` is what the model and the
    artifact show, never longer than the threshold allows. ``info`` is the artifact
    metadata to merge: a ``blob_id`` when the full text was stored, otherwise the
    ``truncation_reason``. It is ``None`` for an output that fits.
    """

    if output_text is None:
        return output_text, None
    service = offload_service if offload_service is not None else _resolve_offload_service()
    threshold = getattr(service, "threshold_chars", None) or getattr(
        settings, "tool_result_offload_threshold_chars", 0
    )
    if not threshold or len(output_text) <= int(threshold):
        return output_text, None
    if service is None:
        enabled = getattr(settings, "tool_result_offload_enabled", False)
        reason = "storage_unavailable" if enabled else "storage_disabled"
        return _cut_unstored_output(output_text, reason)
    if not conversation_id or not user_id:
        return _cut_unstored_output(output_text, "storage_unscoped")

    try:
        from uuid import UUID

        offload = service.offload_if_large(
            conversation_id=UUID(str(conversation_id)),
            user_id=UUID(str(user_id)),
            tool_call_id=tool_call_id,
            tool_name=tool_name or "unknown",
            output_text=output_text,
        )
    except Exception as exc:
        logger.warning("Failed to offload large tool output for %s: %s", tool_name, exc)
        return _cut_unstored_output(output_text, "storage_failed")

    blob_id = offload.get("blob_id")
    if not blob_id:
        return _cut_unstored_output(output_text, "storage_failed")

    return str(offload["output"]), {
        "blob_id": blob_id,
        "blob_size_bytes": offload.get("size_bytes"),
        "output_truncated": True,
    }


def _apply_offload_to_outputs_and_artifacts(
    *,
    outputs: list[dict[str, Any]],
    artifacts: list[dict[str, Any]],
    conversation_id: str | None,
    user_id: str | None,
    offload_service: Any | None = None,
) -> None:
    """Walk paired outputs/artifacts and bound any large outputs in-place."""

    if not outputs or not artifacts:
        return
    service = offload_service if offload_service is not None else _resolve_offload_service()

    artifact_index = {
        artifact.get("tool_call_id"): artifact
        for artifact in artifacts
        if artifact.get("tool_call_id")
    }

    for output in outputs:
        # Skill terminal errors carry this flag: their content must reach the
        # model uncut, because a blob preview would hide the reason it failed.
        #
        # Worker answers used to be exempted here by tool name. They no longer
        # pass through this function at all -- `planning_collect` builds the
        # paired ToolMessage itself from typed results, so there is no name to
        # exempt.
        if output.get("preserve_full_content"):
            continue
        tool_call_id = output.get("tool_call_id")
        public_text, blob_info = apply_tool_output_offload(
            output_text=output.get("content"),
            tool_call_id=tool_call_id,
            tool_name=output.get("name"),
            conversation_id=conversation_id,
            user_id=user_id,
            offload_service=service,
        )
        if blob_info is None:
            continue
        output["content"] = public_text
        artifact = artifact_index.get(tool_call_id)
        if artifact is not None:
            if artifact.get("tool") not in _WIDGET_ARTIFACT_TOOLS:
                # A widget's artifact is already its compact mount descriptor.
                artifact["output"] = public_text
            artifact.update(blob_info)


def build_tool_artifact(
    *,
    tool_call_id: str | None,
    tool_name: str,
    tool_args: Any,
    output_text: str | None,
    error: str | None,
    status: str | None = None,
    max_output_chars: int = 0,
    render: dict[str, Any] | None = None,
    result_status: ResultStatus | None = None,
) -> dict[str, Any]:
    status = status or ("error" if error else "success")
    if result_status is None:
        result_status = (render or {}).get("result_status") or (
            "success" if status == "success" else "error"
        )
    artifact: dict[str, Any] = {
        "tool_call_id": tool_call_id,
        "tool": tool_name,
        "args": tool_args,
        "output": None,
        "error": error,
        "status": status,
        "result_status": result_status,
    }

    if output_text is not None:
        if tool_name in _WIDGET_ARTIFACT_TOOLS:
            output_text = _compact_widget_artifact_output(output_text)
        artifact["output"] = (
            output_text[:max_output_chars]
            if max_output_chars > 0 and len(output_text) > max_output_chars
            else output_text
        )

    if render is not None:
        # The display record is what reaches the live trace, so it says it too.
        render["result_status"] = result_status
        artifact["render"] = render

    return artifact


def _compact_widget_artifact_output(output_text: str) -> str:
    """Store a compact, parseable widget descriptor in artifacts.

    Widget tool results can include a large ``state`` payload. The backend only
    needs the stable mount metadata to derive ``live_widgets``, so keep a small
    JSON object here to avoid truncating the artifact into invalid JSON.
    """
    try:
        parsed = json.loads(output_text)
    except (json.JSONDecodeError, TypeError):
        return output_text

    if not isinstance(parsed, dict) or not parsed.get("widget_id"):
        return output_text

    compact = {
        "widget_id": parsed.get("widget_id"),
        "session_id": parsed.get("session_id", ""),
        "title": parsed.get("title"),
        "status": parsed.get("status", "active"),
        "version": parsed.get("version", 1),
    }
    return json.dumps(compact, separators=(",", ":"), ensure_ascii=False)


def _bind_widget_session_args(
    tool_name: str,
    tool_args: Any,
    conversation_id: str | None,
) -> Any:
    """Bind widget session-scoped tools to the active conversation.

    Widget tools operate inside the current conversation. Models may still emit
    placeholders like ``current_session`` or stale IDs, so normalize those
    arguments here before the MCP tool is invoked.
    """
    if tool_name not in _WIDGET_SESSION_BOUND_TOOLS:
        return tool_args
    if not conversation_id or not isinstance(tool_args, dict):
        return tool_args

    bound_conversation_id = str(conversation_id)
    current_session_id = tool_args.get("session_id")
    if current_session_id == bound_conversation_id:
        return tool_args

    bound_args = dict(tool_args)
    bound_args["session_id"] = bound_conversation_id

    if current_session_id not in (None, "", bound_conversation_id):
        logger.debug(
            "Binding widget tool '%s' session_id from %r to active conversation %s",
            tool_name,
            current_session_id,
            bound_conversation_id,
        )

    return bound_args


def build_rejected_tool_artifacts(
    *,
    tool_calls: list[Any],
    rejected_feedback: dict[str, str],
    max_output_chars: int = 0,
) -> list[dict[str, Any]]:
    artifacts: list[dict[str, Any]] = []

    for raw_tool_call in tool_calls:
        tool_call = normalize_tool_call(raw_tool_call)
        tool_call_id = tool_call.get("id")
        if not tool_call_id or tool_call_id not in rejected_feedback:
            continue

        artifacts.append(
            build_tool_artifact(
                tool_call_id=tool_call_id,
                tool_name=tool_call.get("name") or "unknown",
                tool_args=tool_call.get("args", {}),
                output_text=rejected_feedback[tool_call_id],
                error=None,
                status="rejected",
                max_output_chars=max_output_chars,
            )
        )

    return artifacts


def _validate_client_tool_device_binding(
    tool: Any,
    context_device_id: str | None,
    tool_name: str,
) -> str | None:
    """
    Validate that a client tool is being executed on its bound device.

    This provides defense-in-depth for client tool isolation. The primary
    validation happens inside the tool's dispatch function, but this catches
    mismatches earlier in the execution path.

    Args:
        tool: The tool being executed
        context_device_id: The device_id from the current execution context
        tool_name: The tool name (for error messages)

    Returns:
        Error message if validation fails, None if validation passes
    """
    if not is_client_tool(tool):
        return None

    bound_device_id = get_client_tool_device_id(tool)
    if not bound_device_id:
        return None

    if not context_device_id:
        return (
            f"Client tool '{tool_name}' requires a device context but none was provided. "
            "Ensure the request includes device_id."
        )

    if str(context_device_id) != str(bound_device_id):
        logger.warning(
            "Client tool device mismatch: tool '%s' bound to device %s but context has device %s",
            tool_name,
            bound_device_id,
            context_device_id,
        )
        return (
            f"Client tool '{tool_name}' is bound to a different device. "
            "This tool cannot be executed from the current device session."
        )

    return None


async def ensure_agent_tool_map(
    agent: Any,
    conversation_id: str | None = None,
    user_id: str | None = None,
    device_id: str | None = None,
    tool_scope: str | None = None,
    internal_tools: list[Any] | None = None,
) -> dict[str, Any]:
    """
    Build a tool map for executing tool calls.

    In deferred mode, the execution map is built from the same reduced tool set
    used for model binding (tool_search + pinned + loaded + required internal tools).
    In non-deferred mode, it falls back to all initialized agent tools.

    Client tools are added separately and are always scoped to a specific device.
    Tool discovery may surface both server MCP tools and device-scoped client
    tools, but execution still keeps client tools bound to the active device
    session.

    Args:
        agent: The agent instance
        conversation_id: Optional conversation ID for deferred tool lookup
        user_id: Optional user ID for client tool lookup
        device_id: Optional device ID for client tool scoping

    Returns:
        Dict mapping tool names to tool objects
    """
    if not agent:
        return {}

    initialized_tools = getattr(agent, "tools", None) or []
    client_only_scope = is_client_only_scope(device_id=device_id, tool_scope=tool_scope)
    if not initialized_tools:
        if hasattr(agent, "_init_mcp"):
            await agent._init_mcp()
        elif hasattr(agent, "_init_tools"):
            await agent._init_tools()
        initialized_tools = getattr(agent, "tools", None) or []

    tools = initialized_tools

    # Keep execution permissions aligned with the tools that were actually
    # exposed to the model for this turn.
    if hasattr(agent, "_get_tools_for_binding"):
        try:
            tools = agent._get_tools_for_binding(
                conversation_id=conversation_id,
                user_id=user_id,
                device_id=device_id,
                tool_scope=tool_scope,
                internal_tools=internal_tools,
            )
        except TypeError:
            # Backward-compat fallback for non-keyword signatures.
            tools = agent._get_tools_for_binding(conversation_id)
        manages_client_tools = True
    elif settings.mcp_tool_search_enabled:
        # Safety fallback for custom agents that don't implement binding helpers.
        agent_key = getattr(agent, "agent_config_key", None)
        allowlist = None
        if agent_key:
            allowlist_key = f"{agent_key}_agent_allowed_tools"
            allowlist = getattr(settings, allowlist_key, None) or []
        tool_search = create_tool_search_tool(allowlist=allowlist)
        tools = [] if client_only_scope else list(initialized_tools)
        if not any(getattr(t, "name", None) == tool_search.name for t in tools):
            tools.append(tool_search)
        manages_client_tools = False
    else:
        tools = [] if client_only_scope else list(tools)
        manages_client_tools = False

    # Add client runtime tools (device-scoped, separate from server MCP tools)
    if not manages_client_tools and hasattr(agent, "_get_client_runtime_tools"):
        remote_tools = agent._get_client_runtime_tools(user_id=user_id, device_id=device_id)
        existing_names = {getattr(t, "name", None) for t in tools}
        for tool in remote_tools:
            tool_name = getattr(tool, "name", None)
            if tool_name and tool_name not in existing_names:
                tools.append(tool)
                existing_names.add(tool_name)

    tool_map = {t.name: t for t in tools if getattr(t, "name", None)}

    return tool_map


def _mark_tool_used_if_deferred(
    tool_name: str,
    *,
    tool_metadata: dict[str, Any] | None = None,
) -> None:
    """
    Mark a tool as used in the deferred tool state if applicable.

    This updates the LRU timestamp so frequently-used tools are less
    likely to be evicted.

    Args:
        tool_name: The name of the tool that was executed
        tool_metadata: Metadata of the tool object that actually ran. A client
            tool only refreshes the loaded entry its bound identity matches.
    """
    if not settings.mcp_tool_search_enabled:
        return

    from .deferred_tool_state import get_deferred_tool_state
    from .tool_context import get_tool_context

    ctx = get_tool_context()
    if not ctx.conversation_id:
        return

    state = get_deferred_tool_state()
    metadata = tool_metadata or {}
    if not metadata.get("is_client_tool"):
        state.mark_tool_used(ctx.conversation_id, ctx.agent_key, tool_name)
        return

    try:
        catalog_version = int(metadata.get("catalog_version") or 0)
    except (TypeError, ValueError):
        return
    state.mark_client_tool_used(
        conversation_id=ctx.conversation_id,
        agent_key=ctx.agent_key,
        tool_name=tool_name,
        device_id=metadata.get("device_id"),
        session_id=metadata.get("session_id"),
        user_id=metadata.get("user_id"),
        catalog_version=catalog_version,
        tool_instance_id=str(metadata.get("tool_instance_id") or ""),
    )


def _is_server_mcp_tool(tool: Any) -> bool:
    metadata = getattr(tool, "metadata", None) or {}
    return metadata.get("tool_origin") == TOOL_ORIGIN_SERVER_MCP


def _bind_external_tool(tool_map: dict[str, Any], tool: Any) -> None:
    """Bind a refreshed external tool, replacing a stale entry of the same name.

    A refresh after a reconnect must offer the current tool object, not the one
    bound to the old session. An internal tool already in the map belongs to
    this invocation and is never replaced.
    """
    name = getattr(tool, "name", None)
    if not name:
        return
    existing = tool_map.get(name)
    if existing is not None and not (is_client_tool(existing) or _is_server_mcp_tool(existing)):
        return
    if existing is not tool:
        tool_map[name] = tool
        logger.debug("Bound refreshed tool '%s' into the execution map", name)


def _deferred_agent_key(agent: Any | None) -> str:
    """The deferred-state scope an agent's loads live under.

    Custom agents bind loaded tools under ``tool_state_key``, so reads must use
    it rather than the shared ``agent_config_key``.
    """
    return (
        getattr(agent, "tool_state_key", None)
        or getattr(agent, "agent_config_key", None)
        or "default"
    )


def _is_external_tool(tool: Any) -> bool:
    return is_client_tool(tool) or _is_server_mcp_tool(tool)


async def _authorized_external_tools(
    *,
    agent: Any | None,
    conversation_id: str,
    user_id: str | None,
    device_id: str | None,
    tool_scope: str | None,
) -> list[Any]:
    """The external tools this agent may run now, as its own binding states them.

    Every agent with a binding helper refreshes through it, so execution never
    holds a tool binding would not offer. Only a helper-less caller rebuilds
    the set from deferred state directly.
    """
    if hasattr(agent, "_get_tools_for_binding"):
        try:
            tools = agent._get_tools_for_binding(
                conversation_id=conversation_id,
                user_id=user_id,
                device_id=device_id,
                tool_scope=tool_scope,
            )
        except TypeError:
            tools = agent._get_tools_for_binding(conversation_id)
        return [tool for tool in tools if _is_external_tool(tool)]

    from .deferred_tool_binding import get_deferred_tools_for_binding
    from .mcp_registry import get_global_mcp_manager

    tools: list[Any] = []
    if not is_client_only_scope(device_id=device_id, tool_scope=tool_scope):
        mcp_manager = await get_global_mcp_manager()
        if mcp_manager is not None:
            tools.extend(
                get_deferred_tools_for_binding(
                    conversation_id=conversation_id,
                    agent_key=_deferred_agent_key(agent),
                    mcp_manager=mcp_manager,
                    all_tools=await mcp_manager.get_tools(),
                )
            )
    if device_id:
        tools.extend(
            _bindable_client_runtime_tools(
                agent=agent,
                conversation_id=conversation_id,
                user_id=user_id,
                device_id=device_id,
            )
        )
    return tools


async def _refresh_tool_map_after_search(
    tool_map: dict[str, Any],
    agent: Any | None,
    conversation_id: str | None,
    user_id: str | None,
    device_id: str | None,
    tool_scope: str | None = None,
) -> None:
    """
    Rebuild the execution map's external tools after a tool-loading call.

    A model may call a tool that ``tool_search`` loaded earlier in the same
    turn, so the map must gain it. Loading can also evict a tool, so the map
    must lose that one too: external entries are replaced wholesale by the
    agent's currently authorized set. Internal tools are never touched.

    Args:
        tool_map: The existing tool map to update in-place
        agent: The agent instance (may be None)
        conversation_id: Current conversation ID
        user_id: Current user ID
        device_id: Current device ID
    """
    if not settings.mcp_tool_search_enabled or not conversation_id:
        return

    try:
        authorized = await _authorized_external_tools(
            agent=agent,
            conversation_id=conversation_id,
            user_id=user_id,
            device_id=device_id,
            tool_scope=tool_scope,
        )
    except Exception as e:
        # Don't fail the entire tool execution if refresh fails
        logger.warning("Failed to refresh tool map after tool_search: %s", e)
        return

    authorized_names = {getattr(tool, "name", None) for tool in authorized}
    for name, existing in list(tool_map.items()):
        if _is_external_tool(existing) and name not in authorized_names:
            del tool_map[name]
            logger.debug("Dropped tool '%s' from the execution map: no longer loaded", name)
    for tool in authorized:
        _bind_external_tool(tool_map, tool)


async def recover_missing_tool(
    *,
    tool_name: str,
    tool_map: dict[str, Any],
    agent: Any | None,
    conversation_id: str | None,
    user_id: str | None,
    device_id: str | None,
    tool_scope: str | None = None,
) -> Any | None:
    """
    Best-effort recovery for exact-name tool calls that are absent from the
    current execution map.

    This primarily covers client tools discovered through `tool_search` where
    the model later calls the exact `client__...` name but the execution map
    was built from stale scope state.
    """
    if not tool_name:
        return None

    if settings.mcp_tool_search_enabled and conversation_id:
        await _refresh_tool_map_after_search(
            tool_map=tool_map,
            agent=agent,
            conversation_id=conversation_id,
            user_id=user_id,
            device_id=device_id,
            tool_scope=tool_scope,
        )
        recovered = tool_map.get(tool_name)
        if recovered is not None:
            return recovered

    # Server tool recovery: look up by exact name in the live MCP manager.
    # Covers the case where a server MCP tool was autoloaded via tool_search,
    # the graph paused for HITL, and the in-memory deferred state was lost
    # (server restart, process migration, or LRU eviction past the approval
    # wait window). The tool is still live on the manager, so we can rebind
    # it directly by name.
    if not tool_name.startswith(CLIENT_TOOL_PREFIX):
        if is_client_only_scope(device_id=device_id, tool_scope=tool_scope):
            return None

        # Alias-aware recovery first: the model may call the public alias
        # (e.g. "brave__search") while the live MCP manager exposes the raw name
        # ("search"). Resolve the raw name + server from the loaded deferred
        # state, then rebind under the public alias.
        try:
            from .deferred_tool_binding import _tool_with_call_name
            from .deferred_tool_state import get_deferred_tool_state

            agent_key = _deferred_agent_key(agent)
            state = get_deferred_tool_state()
            server_name = state.get_server_for_loaded_tool(conversation_id, agent_key, tool_name)
            raw_tool_name = state.get_raw_tool_name_for_loaded_tool(
                conversation_id, agent_key, tool_name
            )
            if raw_tool_name and server_name:
                from .mcp_registry import get_global_mcp_manager

                manager = await get_global_mcp_manager()
                if manager is not None:
                    for server_tool in await manager.get_tools():
                        if (
                            getattr(server_tool, "name", None) == raw_tool_name
                            and manager.get_server_for_tool(server_tool) == server_name
                        ):
                            tool_map[tool_name] = _tool_with_call_name(server_tool, tool_name)
                            logger.debug(
                                "Recovered aliased server tool '%s' (raw '%s', server '%s')",
                                tool_name,
                                raw_tool_name,
                                server_name,
                            )
                            return tool_map[tool_name]
        except Exception as exc:
            logger.warning("Failed alias-aware recovery for '%s': %s", tool_name, exc)

        if settings.mcp_tool_search_enabled and conversation_id:
            logger.debug(
                "Skipping raw server-tool recovery for unloaded deferred tool '%s'",
                tool_name,
            )
            return None

        return await _recover_raw_server_tool(
            tool_name=tool_name, tool_map=tool_map, agent=agent, device_id=device_id
        )

    if not device_id:
        return None

    return _recover_client_tool(
        tool_name=tool_name,
        tool_map=tool_map,
        agent=agent,
        conversation_id=conversation_id,
        user_id=user_id,
        device_id=device_id,
        tool_scope=tool_scope,
    )


#: What the model reads when recovery bound a tool the approval gate never saw.
RECOVERED_TOOL_APPROVAL_REFUSAL = (
    "Tool {name} requires the user's approval, and approval was not requested "
    "for this call. It was not run."
)


def _requires_approval(
    tool_call: dict[str, Any],
    tool_map: dict[str, Any],
    *,
    policy: dict[str, Any],
    mcp_manager: Any = None,
) -> bool:
    from .hitl_config import identity_requires_approval, resolve_call_identity

    identity = resolve_call_identity(tool_call, tool_map=tool_map, mcp_manager=mcp_manager)
    return identity_requires_approval(identity, policy)


async def _recover_with_approval_check(
    tool_call: dict[str, Any],
    *,
    tool_map: dict[str, Any],
    policy: dict[str, Any],
    agent: Any | None,
    conversation_id: str | None,
    user_id: str | None,
    device_id: str | None,
    tool_scope: str | None,
) -> tuple[Any | None, bool]:
    """Recover a missing tool, and say whether it now needs an unasked approval.

    The approval gate runs before execution, on the turn's map -- where a
    missing tool has no metadata, so a mutation or a server rule looks like an
    ordinary call. Re-running the policy on the recovered tool closes that.

    Only a verdict that *changed* refuses the call. A call the gate already
    gated by name was interrupted for, and reached here approved; refusing it
    would override the human.
    """
    gated_before = _requires_approval(tool_call, tool_map, policy=policy)
    tool = await recover_missing_tool(
        tool_name=str(tool_call.get("name") or ""),
        tool_map=tool_map,
        agent=agent,
        conversation_id=conversation_id,
        user_id=user_id,
        device_id=device_id,
        tool_scope=tool_scope,
    )
    if tool is None or gated_before:
        return tool, False
    manager = None
    try:
        from .mcp_registry import get_global_mcp_manager

        manager = await get_global_mcp_manager()
    except Exception as exc:  # noqa: BLE001 - identity falls back to tool metadata
        logger.debug("MCP manager unavailable while re-checking approval: %s", exc)
    return tool, _requires_approval(tool_call, tool_map, policy=policy, mcp_manager=manager)


def _agent_permits_server_tool(
    agent: Any, tool: Any, *, manager: Any, device_id: str | None
) -> bool:
    """Whether the agent's own binding filter would ever have bound this tool.

    Recovery re-binds a tool the model named but the turn's map lacks. It must
    apply the filter that built the map -- the per-agent allowlist (with its
    widget exclusion) and a custom agent's spec -- or naming a tool becomes a
    way around both.
    """
    filter_by_allowlist = getattr(agent, "_filter_tools_by_allowlist", None)
    if callable(filter_by_allowlist):
        if not filter_by_allowlist([tool]):
            return False
    else:
        agent_key = getattr(agent, "agent_config_key", None)
        allowlist = list(getattr(settings, f"{agent_key}_agent_allowed_tools", None) or [])
        if allowlist:
            server_name = manager.get_server_for_tool(tool) if manager is not None else None
            if getattr(tool, "name", None) not in allowlist and server_name not in allowlist:
                return False

    spec = getattr(agent, "spec", None)
    if spec is not None:
        from .custom_agent_runtime import filter_tools_for_custom_agent

        kept, _ = filter_tools_for_custom_agent([tool], spec, request_device_id=device_id)
        return bool(kept)
    return True


async def _recover_raw_server_tool(
    *,
    tool_name: str,
    tool_map: dict[str, Any],
    agent: Any | None,
    device_id: str | None,
) -> Any | None:
    """Re-bind a live server MCP tool by exact name, inside the agent's scope.

    With no agent there is no scope to check the tool against, so nothing is
    re-bound: an unscoped call is not an authorized one.
    """
    if agent is None:
        logger.info("Refused raw recovery of '%s': no agent scope", tool_name)
        return None
    try:
        from .mcp_registry import get_global_mcp_manager

        manager = await get_global_mcp_manager()
        if manager is None:
            return None
        refused = False
        for server_tool in await manager.get_tools():
            if getattr(server_tool, "name", None) != tool_name:
                continue
            if not _agent_permits_server_tool(
                agent, server_tool, manager=manager, device_id=device_id
            ):
                refused = True
                continue
            tool_map[tool_name] = server_tool
            logger.debug("Recovered missing server tool '%s' from MCP manager", tool_name)
            return server_tool
        if refused:
            logger.info("Refused recovery of '%s': outside the agent's tool scope", tool_name)
    except Exception as exc:
        logger.warning("Failed recovering missing server tool '%s': %s", tool_name, exc)
    return None


def _bindable_client_runtime_tools(
    *,
    agent: Any | None,
    conversation_id: str | None,
    user_id: str | None,
    device_id: str,
) -> list[Any]:
    """Device tools an agent without a binding helper may run by exact name.

    Raw web providers are never among them, and in deferred mode only tools
    loaded for this conversation's active session are.
    """
    from .deferred_tool_binding import loaded_client_tools_for_binding
    from .tool_selection import ToolLoadingPolicy

    exclusions = ToolLoadingPolicy().exclusions
    candidates = [
        tool
        for tool in get_client_runtime_tools(user_id=user_id, device_id=device_id)
        if not (
            {
                getattr(tool, "name", ""),
                (getattr(tool, "metadata", None) or {}).get("source_tool_name"),
            }
            & exclusions
        )
    ]
    if not settings.mcp_tool_search_enabled:
        return candidates

    session = get_active_client_runtime_session(user_id=user_id, device_id=device_id)
    return loaded_client_tools_for_binding(
        candidates,
        conversation_id=conversation_id,
        agent_key=_deferred_agent_key(agent),
        user_id=user_id,
        device_id=device_id,
        session_id=session.session_id if session is not None else None,
    )


def _recover_client_tool(
    *,
    tool_name: str,
    tool_map: dict[str, Any],
    agent: Any | None,
    conversation_id: str | None,
    user_id: str | None,
    device_id: str,
    tool_scope: str | None,
) -> Any | None:
    """Re-bind a device tool by exact name.

    Recovery offers nothing binding would not: an agent recovers from its own
    binding, which in deferred mode holds only the client tools loaded for this
    session. The device catalog holds every tool the sidecar exposes, including
    ones the agent may not use or that were never loaded.
    """
    try:
        if hasattr(agent, "_get_tools_for_binding"):
            candidates = agent._get_tools_for_binding(
                conversation_id=conversation_id,
                user_id=user_id,
                device_id=device_id,
                tool_scope=tool_scope,
            )
        else:
            candidates = _bindable_client_runtime_tools(
                agent=agent,
                conversation_id=conversation_id,
                user_id=user_id,
                device_id=device_id,
            )
        for client_tool in candidates:
            if getattr(client_tool, "name", None) != tool_name:
                continue
            tool_map[tool_name] = client_tool
            logger.debug(
                "Recovered missing client tool '%s' from active runtime catalog", tool_name
            )
            return client_tool
    except Exception as exc:
        logger.warning("Failed recovering missing client tool '%s': %s", tool_name, exc)

    return None


async def invoke_tool(tool: Any, tool_args: Any) -> Any:
    """Execute a tool, preferring async paths to avoid blocking the event loop.

    Priority: coroutine attr → ainvoke → invoke (via asyncio.to_thread) → callable.
    Sync fallbacks are wrapped in ``asyncio.to_thread`` so MCP or other I/O-bound
    tools never block the running event loop.

    No ``config`` is passed, deliberately. Every ``Runnable`` sets
    ``var_child_runnable_config`` to its own child config while it runs, and
    both hops taken here — ``asyncio.create_task`` in ``invoke_tool_attempt``
    and ``asyncio.to_thread`` below — copy the current context, so a tool
    invoked with no config inherits the run that called it.

    A config parameter *here* would in fact be inert: this is the outermost
    call of a tool the model asked for, so the caller's config and the ambient
    context name the same parent. The damage is done one level down, at a
    nested provider call inside a product tool — ``web_tools._call_provider``
    is the one that matters — where handing over an upstream config replaces
    the active product-tool context and the provider run comes out a *sibling*
    of the tool that made it. Which is why the parameter is absent from the
    whole chain rather than only from the place it would hurt: an inert
    parameter is an invitation to thread it further.

    With LangSmith tracing enabled the run-tree contextvar papers over that
    mistake; with tracing off nothing does.
    ``tests/test_tool_trace_parenting.py`` pins the topology with tracing
    explicitly disabled, and the web-tool cases there are the ones that fail if
    a nested call starts forwarding.
    """
    if getattr(tool, "response_format", None) == "content_and_artifact":
        # Only the MCP adapter makes these.
        return await call_mcp_tool(tool, tool_args)

    if getattr(tool, "coroutine", None):
        return await tool.ainvoke(tool_args)

    ainvoke = getattr(tool, "ainvoke", None)
    if callable(ainvoke):
        return await ainvoke(tool_args)

    invoke = getattr(tool, "invoke", None)
    if callable(invoke):
        return await asyncio.to_thread(invoke, tool_args)

    if callable(tool):
        return await asyncio.to_thread(tool, tool_args)

    raise TypeError("Tool has no invoke/ainvoke and is not callable")


@dataclass(frozen=True)
class AttemptOutcome:
    result: Any = None
    exception: BaseException | None = None
    elapsed_ms: int = 0
    cancellation_attempted: bool = False
    cancellation_completed: bool = False
    timeout_phase: str = "none"


def _consume_abandoned_task_exception(task: asyncio.Task[Any]) -> None:
    """Retrieve a terminal exception from work abandoned at its hard deadline."""
    with suppress(asyncio.CancelledError):
        task.exception()


def _cancel_and_consume_task(task: asyncio.Task[Any]) -> None:
    """Cancel child work and consume its terminal state without awaiting it."""
    task.cancel()
    task.add_done_callback(_consume_abandoned_task_exception)


async def invoke_tool_attempt(
    tool: Any,
    tool_args: Any,
    *,
    policy: ToolExecutionPolicy,
    remaining_total_seconds: float | None,
) -> AttemptOutcome:
    """Invoke one tool attempt under soft-cancel and hard-abandon deadlines."""
    started_at = time.monotonic()
    if remaining_total_seconds is None or remaining_total_seconds == math.inf:
        cumulative_seconds = None
    elif math.isnan(remaining_total_seconds) or remaining_total_seconds == -math.inf:
        cumulative_seconds = 0.0
    else:
        cumulative_seconds = max(0.0, remaining_total_seconds)

    if cumulative_seconds == 0:
        return AttemptOutcome(
            exception=TimeoutError("Tool cumulative deadline exhausted before attempt start"),
            elapsed_ms=max(0, round((time.monotonic() - started_at) * 1000)),
            timeout_phase="hard_timeout",
        )

    if policy.outer_timeout_disabled:
        soft_seconds = cumulative_seconds
        hard_seconds = cumulative_seconds
    else:
        soft_seconds = policy.timeout_seconds
        hard_seconds = policy.hard_timeout_seconds
        if cumulative_seconds is not None:
            soft_seconds = min(soft_seconds, cumulative_seconds)
            hard_seconds = min(hard_seconds, cumulative_seconds)

    hard_deadline = started_at + hard_seconds if hard_seconds is not None else None
    task = asyncio.create_task(invoke_tool(tool, tool_args))

    try:
        done, _ = await asyncio.wait({task}, timeout=soft_seconds)
    except asyncio.CancelledError:
        _cancel_and_consume_task(task)
        raise
    if done:
        try:
            result = task.result()
        except BaseException as exc:
            return AttemptOutcome(
                exception=exc,
                elapsed_ms=max(0, round((time.monotonic() - started_at) * 1000)),
            )
        return AttemptOutcome(
            result=result,
            elapsed_ms=max(0, round((time.monotonic() - started_at) * 1000)),
        )

    task.cancel()
    hard_wait_seconds = (
        None if hard_deadline is None else max(0.0, hard_deadline - time.monotonic())
    )
    try:
        done, _ = await asyncio.wait({task}, timeout=hard_wait_seconds)
    except asyncio.CancelledError:
        _cancel_and_consume_task(task)
        raise
    cancellation_completed = policy.cancellation != "abandon_only"

    if done:
        try:
            task.result()
        except asyncio.CancelledError:
            timeout_exception: BaseException = TimeoutError(f"Tool timed out after {soft_seconds}s")
        except BaseException as exc:
            return AttemptOutcome(
                exception=exc,
                elapsed_ms=max(0, round((time.monotonic() - started_at) * 1000)),
                cancellation_attempted=True,
                cancellation_completed=cancellation_completed,
                timeout_phase="soft_timeout",
            )
        else:
            timeout_exception = TimeoutError(f"Tool timed out after {soft_seconds}s")

        return AttemptOutcome(
            exception=timeout_exception,
            elapsed_ms=max(0, round((time.monotonic() - started_at) * 1000)),
            cancellation_attempted=True,
            cancellation_completed=cancellation_completed,
            timeout_phase="soft_timeout",
        )

    task.add_done_callback(_consume_abandoned_task_exception)
    return AttemptOutcome(
        exception=TimeoutError(
            f"Tool timed out after {soft_seconds}s and did not stop before {hard_seconds}s"
        ),
        elapsed_ms=max(0, round((time.monotonic() - started_at) * 1000)),
        cancellation_attempted=True,
        cancellation_completed=False,
        timeout_phase="hard_timeout",
    )


async def invoke_tool_with_policy(
    tool: Any,
    tool_args: Any,
    *,
    tool_name: str,
    tool_map: dict[str, Any] | None = None,
    replay_safe: bool = True,
) -> tuple[Any | None, dict[str, Any] | None, str | None, dict[str, Any]]:
    """Invoke retries and server-MCP reconnects under one resolved policy deadline.

    ``replay_safe=False`` is a write: whatever the tool's policy claims, it is
    sent again only after a failure that proves the first send never left.
    """
    invocation_kind = _tool_invocation_kind(tool)
    try:
        policy = resolve_tool_execution_policy(
            tool,
            exposed_tool_name=tool_name,
            invocation_kind=invocation_kind,
        )
    except (AmbiguousToolExecutionPolicyError, ToolExecutionPolicyValidationError) as exc:
        logger.error("Invalid tool execution policy for %s: %s", tool_name, exc)
        summary = ToolErrorSummary(
            error_type="configuration",
            failure_retryable=False,
            message=("Tool execution is unavailable because its server policy is invalid."),
            hint="Use another available tool or report the configuration problem.",
            attempts=0,
        )
        model_content, artifact_detail = build_tool_error_payloads(
            summary,
            tool_name=tool_name,
            exception=exc,
            policy_retry_allowed=False,
            effect=FailureEffect.REJECTED,
        )
        return (
            None,
            artifact_detail,
            model_content,
            {
                "attempts": 0,
                "attempt_history": [],
            },
        )
    policy_snapshot = _policy_snapshot(policy)
    policy_retry_allowed = replay_safe and (
        (policy.retry_safe or policy.idempotent)
        or (policy.identity.tool_origin, policy.identity.qualified_tool_id)
        in _RETRY_COMPATIBILITY_ALLOWLIST
    )
    # Until an attempt fails some other way than on a closed send stream,
    # nothing has reached the tool.
    reached_tool = False
    started_at = time.monotonic()
    attempts = 0
    attempt_history: list[dict[str, Any]] = []
    current_tool = tool

    # A closed in-memory MCP send stream rejects the request before it can be
    # handed to the server. It is therefore safe to refresh that transport once
    # even for a mutating tool whose ordinary retry policy is intentionally
    # disabled. This is distinct from ``BrokenResourceError``, which can occur
    # after transport progress and must still respect retry_safe/idempotent.
    pre_send_session_retry_limit = policy.max_attempts + 1

    while attempts < pre_send_session_retry_limit:
        remaining_total_seconds = (
            None
            if policy.outer_timeout_disabled
            else max(
                0.0,
                policy.total_timeout_seconds - (time.monotonic() - started_at),
            )
        )
        attempts += 1
        with tool_policy_context(policy):
            outcome = await invoke_tool_attempt(
                current_tool,
                tool_args,
                policy=policy,
                remaining_total_seconds=remaining_total_seconds,
            )

        if outcome.exception is None:
            attempt_history.append(
                _attempt_record(
                    policy=policy,
                    tool_name=tool_name,
                    attempt=attempts,
                    outcome=outcome,
                    summary=None,
                    policy_retry_allowed=policy_retry_allowed,
                    auto_retry_allowed=False,
                )
            )
            diagnostics = {
                "attempts": attempts,
                "attempt_history": attempt_history[-5:],
                "policy": policy_snapshot,
            }
            return outcome.result, None, None, diagnostics

        if isinstance(outcome.exception, GraphBubbleUp):
            # An interrupt or a parent command. The catch-all below exists so a
            # broken tool becomes model-visible feedback rather than ending the
            # turn; a control decision is neither broken nor the model's to see.
            raise outcome.exception

        reached_tool = reached_tool or not _is_closed_send_stream(outcome.exception, policy)
        summary = classify_tool_error(
            outcome.exception,
            tool_name=tool_name,
            timeout_seconds=policy.timeout_seconds,
            attempts=attempts,
        )
        remaining_after_attempt = max(
            0.0,
            policy.total_timeout_seconds - (time.monotonic() - started_at),
        )
        ordinary_retry_allowed = (
            summary.failure_retryable
            and policy_retry_allowed
            and attempts < policy.max_attempts
            and remaining_after_attempt > 0
        )
        pre_send_session_retry_allowed = (
            _is_closed_send_stream(outcome.exception, policy)
            and not policy_retry_allowed
            and attempts == 1
            and attempts < pre_send_session_retry_limit
            and remaining_after_attempt > 0
        )
        auto_retry_allowed = ordinary_retry_allowed or pre_send_session_retry_allowed
        attempt_history.append(
            _attempt_record(
                policy=policy,
                tool_name=tool_name,
                attempt=attempts,
                outcome=outcome,
                summary=summary,
                policy_retry_allowed=policy_retry_allowed,
                auto_retry_allowed=auto_retry_allowed,
            )
        )

        if auto_retry_allowed:
            if (
                summary.error_type == ToolErrorKind.SESSION.value
                and policy.identity.tool_origin == "server_mcp"
            ):
                current_tool, reconnect_exc = await _reconnect_server_tool(
                    tool_name,
                    remaining_total_seconds=remaining_after_attempt,
                )
                if reconnect_exc is not None or current_tool is None:
                    final_exc = reconnect_exc or RuntimeError("MCP reconnect returned no tool")
                    attempts += 1
                    summary = classify_tool_error(
                        final_exc,
                        tool_name=tool_name,
                        timeout_seconds=policy.timeout_seconds,
                        attempts=attempts,
                    )
                    outcome = AttemptOutcome(exception=final_exc)
                    attempt_history.append(
                        _attempt_record(
                            policy=policy,
                            tool_name=tool_name,
                            attempt=attempts,
                            outcome=outcome,
                            summary=summary,
                            policy_retry_allowed=policy_retry_allowed,
                            auto_retry_allowed=False,
                        )
                    )
                else:
                    if tool_map is not None:
                        tool_map[tool_name] = current_tool
                    continue
            else:
                continue

        model_content, artifact_detail = build_tool_error_payloads(
            summary,
            tool_name=tool_name,
            exception=outcome.exception,
            policy_retry_allowed=policy_retry_allowed,
            effect=None if reached_tool else FailureEffect.REJECTED,
        )
        artifact_detail["attempt_history"] = attempt_history[-5:]
        artifact_detail["policy"] = policy_snapshot
        return (
            None,
            artifact_detail,
            model_content,
            {
                "attempts": attempts,
                "attempt_history": attempt_history[-5:],
                "policy": policy_snapshot,
            },
        )

    raise RuntimeError("Tool execution attempt loop ended without an outcome")


def _is_closed_send_stream(exc: BaseException, policy: ToolExecutionPolicy) -> bool:
    """A server-MCP request refused by its own transport before it was sent."""
    return (
        isinstance(exc, ClosedResourceError) and policy.identity.tool_origin == "server_mcp"
    )


def _tool_invocation_kind(tool: Any) -> str:
    metadata = getattr(tool, "metadata", None)
    if isinstance(metadata, dict) and metadata.get("tool_origin") in {
        "client_mcp",
        "client_skill",
    }:
        return "client_runtime"
    if getattr(tool, "coroutine", None) or callable(getattr(tool, "ainvoke", None)):
        return "native_async"
    return "sync_thread"


def _policy_snapshot(policy: ToolExecutionPolicy) -> dict[str, Any]:
    identity = policy.identity
    return make_json_safe(
        {
            "tool_origin": identity.tool_origin,
            "qualified_tool_id": identity.qualified_tool_id,
            "exposed_tool_name": identity.exposed_tool_name,
            "source_tool_name": identity.source_tool_name,
            "server_name": identity.server_name,
            "timeout_seconds": policy.timeout_seconds,
            "hard_timeout_seconds": policy.hard_timeout_seconds,
            "total_timeout_seconds": policy.total_timeout_seconds,
            "max_attempts": policy.max_attempts,
            "retry_safe": policy.retry_safe,
            "idempotent": policy.idempotent,
            "metadata_trusted": policy.metadata_trusted,
            "outer_timeout_disabled": policy.outer_timeout_disabled,
            "cancellation": policy.cancellation,
            "client_execution_timeout_seconds": (policy.client_execution_timeout_seconds),
            "client_response_timeout_seconds": policy.client_response_timeout_seconds,
            "policy_source": policy.policy_source,
            "policy_config_keys": list(policy.policy_config_keys),
            "timeout_hint": policy.timeout_hint,
        }
    )


def _attempt_record(
    *,
    policy: ToolExecutionPolicy,
    tool_name: str,
    attempt: int,
    outcome: AttemptOutcome,
    summary: ToolErrorSummary | None,
    policy_retry_allowed: bool,
    auto_retry_allowed: bool,
) -> dict[str, Any]:
    record = {
        "attempt": attempt,
        "tool_name": tool_name,
        "tool_origin": policy.identity.tool_origin,
        "qualified_tool_id": policy.identity.qualified_tool_id,
        "policy_source": policy.policy_source,
        "policy_config_keys": list(policy.policy_config_keys),
        "metadata_trusted": policy.metadata_trusted,
        "timeout_seconds": policy.timeout_seconds,
        "hard_timeout_seconds": policy.hard_timeout_seconds,
        "total_timeout_seconds": policy.total_timeout_seconds,
        "elapsed_ms": outcome.elapsed_ms,
        "failure_retryable": summary.failure_retryable if summary else False,
        "policy_retry_allowed": policy_retry_allowed,
        "auto_retry_allowed": auto_retry_allowed,
        "error_type": summary.error_type if summary else None,
        "retryable": (summary.failure_retryable and policy_retry_allowed if summary else False),
        "cancellation": policy.cancellation,
        "cancellation_attempted": outcome.cancellation_attempted,
        "cancellation_completed": outcome.cancellation_completed,
        "timeout_phase": outcome.timeout_phase,
    }
    logger.info(
        "tool_execution_attempt",
        extra={"tool_execution": make_json_safe(record)},
    )
    return record


async def _reconnect_server_tool(
    tool_name: str,
    *,
    remaining_total_seconds: float,
) -> tuple[Any | None, BaseException | None]:
    async def _reconnect() -> Any:
        from .mcp_registry import get_global_mcp_manager

        manager = await get_global_mcp_manager()
        return await manager.reconnect_and_get_tool(tool_name)

    if remaining_total_seconds <= 0:
        return None, TimeoutError("Tool cumulative deadline exhausted before reconnect")

    task = asyncio.create_task(_reconnect())
    try:
        done, _ = await asyncio.wait({task}, timeout=remaining_total_seconds)
    except asyncio.CancelledError:
        _cancel_and_consume_task(task)
        raise
    if not done:
        _cancel_and_consume_task(task)
        return None, TimeoutError("MCP reconnect exceeded the cumulative tool deadline")
    try:
        return task.result(), None
    except BaseException as exc:
        return None, exc


# ---------------------------------------------------------- execute_tool_calls parts


@dataclass(frozen=True)
class _ToolCallRefusal:
    """Why a call was refused before it ran, as the model and the artifact report it."""

    summary: ToolErrorSummary
    exception: BaseException


@dataclass(frozen=True)
class _ToolCallContext:
    """The turn-wide inputs the per-call checks read."""

    tool_map: dict[str, Any]
    approval_policy: dict[str, Any]
    agent: Any | None
    conversation_id: str | None
    user_id: str | None
    device_id: str | None
    tool_scope: str | None
    client_only_scope: bool


def _approval_policy(hitl_policy: dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(hitl_policy, dict):
        return hitl_policy
    from .hitl_config import build_global_policy

    return build_global_policy()


def _refusal(
    kind: ToolErrorKind,
    *,
    message: str,
    hint: str,
    exception: BaseException,
) -> _ToolCallRefusal:
    return _ToolCallRefusal(
        summary=ToolErrorSummary(
            error_type=kind.value,
            failure_retryable=False,
            message=message,
            hint=hint,
            attempts=1,
        ),
        exception=exception,
    )


async def _widget_refusal(
    tool_name: str | None,
    tool_args: Any,
    conversation_id: str | None,
) -> _ToolCallRefusal | None:
    """Refuse a call on a widget that this conversation does not have, or not like this.

    These tools take only a ``widget_id``, so an id from another conversation would
    read, overwrite or close that conversation's widget. Without a conversation there
    is nothing to compare with, and the call is left alone.

    An update that cannot apply is refused here as well as by the widget server. Only
    here is it certain that nothing was sent, so that no background turn has to stop
    and ask what became of it.
    """
    if tool_name not in _WIDGET_ID_SCOPED_TOOLS:
        return None
    if not conversation_id or not isinstance(tool_args, dict):
        return None
    widget_id = str(tool_args.get("widget_id") or "").strip()
    if not widget_id:
        return None

    try:
        record = await get_widget_store().get(widget_id)
    except Exception:
        logger.warning(
            "Could not check widget %s against conversation %s",
            widget_id,
            conversation_id,
            exc_info=True,
        )
        message = "The widget store cannot be reached, so the widget was not touched."
        return _refusal(
            ToolErrorKind.NETWORK,
            message=message,
            hint="Go on without the widget, or try again later.",
            exception=ConnectionError(message),
        )

    if record is None:
        message = f"Widget {widget_id} does not exist. It may have expired."
        return _refusal(
            ToolErrorKind.NOT_FOUND,
            message=message,
            hint="Create a widget in this conversation with widget_create.",
            exception=LookupError(message),
        )
    if str(record.session_id) != str(conversation_id):
        logger.warning(
            "Refused %s for widget %s: owned by another conversation", tool_name, widget_id
        )
        message = (
            f"Widget {widget_id} belongs to a different conversation and is not available "
            "here. Live widgets do not carry across conversations."
        )
        return _refusal(
            ToolErrorKind.PERMISSION,
            message=message,
            hint="Create a widget in this conversation with widget_create.",
            exception=PermissionError(message),
        )
    if tool_name == "widget_update":
        return _stale_update_refusal(record, tool_args.get("version"))
    return None


def _stale_update_refusal(record: WidgetRecord, version: Any) -> _ToolCallRefusal | None:
    if not isinstance(version, int):
        # The argument check says what is wrong with it.
        return None
    try:
        check_replaceable(
            record.widget_id,
            status=record.status,
            version=record.version,
            expected_version=version,
        )
    except (WidgetClosedError, WidgetVersionConflictError) as exc:
        closed = isinstance(exc, WidgetClosedError)
        return _refusal(
            ToolErrorKind.ARGUMENT,
            message=f"{exc}.",
            hint=(
                "Create a new widget with widget_create."
                if closed
                else "Read it with widget_get_state, then update the version you read."
            ),
            exception=exc,
        )
    return None


def _missing_name_refusal(tool_name: str | None) -> _ToolCallRefusal | None:
    # ``normalize_tool_call`` substitutes the sentinel "unknown" when no name
    # was provided, so an absent/blank name surfaces as that sentinel rather
    # than a falsy value.
    if tool_name and tool_name != "unknown":
        return None
    return _refusal(
        ToolErrorKind.ARGUMENT,
        message="Tool name is missing.",
        hint="Provide the tool name to call, or inspect available tools if unsure.",
        exception=ValueError("Tool name is missing."),
    )


def _unbound_tool_refusal(tool_name: str) -> _ToolCallRefusal:
    if tool_name.startswith(CLIENT_TOOL_PREFIX):
        message = f"Client tool {tool_name} is not available for the current device session."
        hint = (
            "The device may be disconnected. Ask the user to reconnect, "
            "or use another available tool."
        )
    else:
        message = f"Tool {tool_name} is not currently bound."
        hint = (
            "Use a currently bound suitable tool if one exists. If the needed "
            "capability is missing or ambiguous, use tool_search to discover it."
        )
    return _refusal(
        ToolErrorKind.NOT_FOUND,
        message=message,
        hint=hint,
        exception=LookupError(message),
    )


async def _resolve_call_tool(
    tool_call: dict[str, Any],
    tool_name: str,
    context: _ToolCallContext,
) -> tuple[Any | None, _ToolCallRefusal | None]:
    """The bound tool, else one recovery can bind, else why there is none."""
    tool = context.tool_map.get(tool_name)
    if not tool:
        tool, needs_unasked_approval = await _recover_with_approval_check(
            tool_call,
            tool_map=context.tool_map,
            policy=context.approval_policy,
            agent=context.agent,
            conversation_id=context.conversation_id,
            user_id=context.user_id,
            device_id=context.device_id,
            tool_scope=context.tool_scope,
        )
        if tool and needs_unasked_approval:
            message = RECOVERED_TOOL_APPROVAL_REFUSAL.format(name=tool_name)
            return None, _refusal(
                ToolErrorKind.PERMISSION,
                message=message,
                hint="Tell the user this action needs their approval.",
                exception=PermissionError(message),
            )
    if not tool:
        return None, _unbound_tool_refusal(tool_name)
    return tool, None


def _declares_mutation(tool: Any) -> bool:
    metadata = getattr(tool, "metadata", None)
    return isinstance(metadata, dict) and bool(metadata.get("mutation"))


def _client_scope_refusal(
    _tool: Any,
    tool_name: str,
    context: _ToolCallContext,
) -> _ToolCallRefusal | None:
    if not (context.client_only_scope and tool_name in SERVER_ONLY_WEB_TOOL_NAMES):
        return None
    message = "Server web access is unavailable in client-only tool scope."
    return _refusal(
        ToolErrorKind.PERMISSION,
        message=message,
        hint="Use a suitable tool from the active client device instead.",
        exception=PermissionError(message),
    )


def _device_binding_refusal(
    tool: Any,
    tool_name: str,
    context: _ToolCallContext,
) -> _ToolCallRefusal | None:
    device_error = _validate_client_tool_device_binding(tool, context.device_id, tool_name)
    if not device_error:
        return None
    return _refusal(
        ToolErrorKind.PERMISSION,
        message=f"Client tool {tool_name} cannot execute from the current device session.",
        hint="Ask the user to use the bound device, or choose another available tool.",
        exception=PermissionError(device_error),
    )


#: The argument that carries a widget's state. Models often send it as text, or as
#: almost-JSON, which the widget contract can read and a JSON Schema only refuses.
_WIDGET_STATE_ARGUMENTS = {
    "widgets::widget_create": "initial_state",
    "widgets::widget_update": "state",
}


def _with_widget_state_read(tool: Any, arguments: Any) -> Any:
    metadata = getattr(tool, "metadata", None)
    qualified_id = metadata.get("qualified_tool_id") if isinstance(metadata, dict) else None
    field = _WIDGET_STATE_ARGUMENTS.get(str(qualified_id))
    if field is None or not isinstance(arguments, dict) or field not in arguments:
        return arguments
    try:
        return {**arguments, field: read_widget_state(arguments[field], field=field)}
    except ValueError as exc:
        raise InvalidToolArgumentsError(f"Invalid arguments: {exc}") from None


def _checked_arguments(tool: Any, arguments: Any) -> Any:
    """``arguments`` as they are sent, or :class:`InvalidToolArgumentsError`."""
    schema = getattr(tool, "args_schema", None)
    if isinstance(schema, dict):
        return prepare_mcp_arguments(schema, _with_widget_state_read(tool, arguments or {}))
    if (
        isinstance(schema, type)
        and issubclass(schema, BaseModel)
        # Such a tool words its own refusal, and gives it without running.
        and not getattr(tool, "handle_validation_error", False)
    ):
        try:
            schema.model_validate(arguments or {})
        except ValidationError as exc:
            raise invalid_input(exc) from None
    return arguments


def _argument_refusal(exc: InvalidToolArgumentsError) -> _ToolCallRefusal:
    return _refusal(
        ToolErrorKind.ARGUMENT,
        message=str(exc),
        hint="Correct the named fields, then call the tool again.",
        exception=exc,
    )


def refused_arguments(
    tool: Any, tool_call: dict[str, Any], conversation_id: str | None
) -> str | None:
    """What the model is told when the tool's schema refuses this call's arguments.

    For the steps before the pipeline: such a call is never sent, so nobody is asked
    to approve it and no receipt is reserved for it.
    """
    name = str(tool_call.get("name") or "")
    arguments = _bind_widget_session_args(name, tool_call.get("args") or {}, conversation_id)
    try:
        _checked_arguments(tool, arguments)
    except InvalidToolArgumentsError as exc:
        refusal = _argument_refusal(exc)
        content, _ = build_tool_error_payloads(
            refusal.summary, tool_name=name, exception=exc, policy_retry_allowed=False
        )
        return content
    return None


#: Checks on a resolved tool, in order, before it runs.
_BOUND_TOOL_CHECKS = (_client_scope_refusal, _device_binding_refusal)


async def _pre_check_tool_call(
    tool_call: dict[str, Any],
    tool_name: str | None,
    tool_args: Any,
    context: _ToolCallContext,
) -> tuple[Any | None, _ToolCallRefusal | None]:
    """The tool to run, or the first check that refuses the call.

    In order: the widget it addresses, a missing name, a missing tool (after
    recovery), the client-only scope, the client device binding.
    """
    refusal = await _widget_refusal(tool_name, tool_args, context.conversation_id)
    if refusal is None:
        refusal = _missing_name_refusal(tool_name)
    if refusal is not None:
        return None, refusal

    tool, refusal = await _resolve_call_tool(tool_call, tool_name, context)
    if refusal is not None:
        return None, refusal

    for check in _BOUND_TOOL_CHECKS:
        refusal = check(tool, tool_name, context)
        if refusal is not None:
            return None, refusal
    return tool, None


class _ToolCallResults:
    """The outputs, artifacts and images ``execute_tool_calls`` accumulates, in call order."""

    def __init__(self, *, artifact_max_output_chars: int) -> None:
        self.artifact_max_output_chars = artifact_max_output_chars
        self.outputs: list[dict[str, Any]] = []
        self.artifacts: list[dict[str, Any]] = []
        self.images: list[dict[str, str]] = []

    def append_refusal(
        self,
        refusal: _ToolCallRefusal,
        *,
        tool_call_id: str | None,
        tool_name: str,
        tool_args: Any,
    ) -> None:
        model_content, artifact_detail = build_tool_error_payloads(
            refusal.summary,
            tool_name=tool_name,
            exception=refusal.exception,
            policy_retry_allowed=False,
            effect=FailureEffect.REJECTED,
        )
        self.append_error(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            tool_args=tool_args,
            model_content=model_content,
            artifact_detail=artifact_detail,
        )

    def append_error(
        self,
        *,
        tool_call_id: str | None,
        tool_name: str,
        tool_args: Any,
        model_content: str,
        artifact_detail: dict[str, Any],
    ) -> None:
        """Append a compact-error output/artifact pair with an error render.

        Shared by missing-name, missing-tool, device-binding, policy-timeout,
        and exception failures so every error path renders identically.
        """
        normalized = normalize_tool_result_for_rendering(model_content, tool_name=tool_name)
        render = dict(normalized.render)
        if not artifact_detail.get("skill_terminal_error"):
            _bound_render(render, model_content)
        render["type"] = "error"
        render["error"] = str(
            artifact_detail.get("diagnostic")
            or artifact_detail.get("error_type")
            or "Tool execution failed"
        )
        output: dict[str, Any] = {
            "tool_call_id": tool_call_id,
            "name": tool_name,
            "content": model_content,
            "render": render,
        }
        if artifact_detail.get("skill_terminal_error"):
            # The complete skill terminal error must reach the model verbatim,
            # bypassing ordinary truncation and blob offload.
            output["preserve_full_content"] = True
        self.outputs.append(output)
        artifact = build_tool_artifact(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            tool_args=tool_args,
            output_text=model_content,
            error=str(artifact_detail.get("diagnostic") or artifact_detail.get("error_type")),
            max_output_chars=self.artifact_max_output_chars,
            render=render,
        )
        artifact.update(artifact_detail)
        self.artifacts.append(artifact)

    def append_result(
        self,
        result: Any,
        *,
        canonical_tool_name: str,
        tool_call_id: str | None,
        tool_name: str,
        tool_args: Any,
        execution_detail: dict[str, Any],
        capture_images: bool,
        descriptor_tool: bool = False,
        server_owned: bool = False,
    ) -> None:
        public_result = (
            sanitize_public_image_fields(make_json_safe(result))
            if canonical_tool_name == "brave_image_search"
            else result
        )
        descriptor = None
        if descriptor_tool:
            # The descriptor belongs to the artifact, not to the model's context.
            public_result, descriptor = split_rich_item_result(public_result)
            result = public_result
        outcome = read_tool_outcome(public_result, server_owned=server_owned)
        normalized_result = normalize_tool_result_for_rendering(
            public_result,
            tool_name=tool_name,
            error=None if outcome.declared else outcome.error,
        )
        result_text = normalized_result.model_content
        render = normalized_result.render
        if outcome.error is not None:
            render.update(type="error", error=outcome.error)
        _bound_render(render, result_text)

        self.outputs.append(
            {
                "tool_call_id": tool_call_id,
                "name": tool_name,
                "content": result_text,
                "render": render,
            }
        )
        artifact = build_tool_artifact(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            tool_args=tool_args,
            output_text=result_text,
            error=outcome.error,
            max_output_chars=self.artifact_max_output_chars,
            render=render,
            result_status=outcome.status,
        )
        artifact.update(execution_detail)
        if outcome.status == "error":
            # The tool returned this itself: it ran, and answered with a failure.
            artifact[FailureEffect.REPORTED.value] = True
        _attach_rich_candidates_to_artifact(
            artifact,
            raw_result=result,
            result_text=result_text,
            render=render,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            descriptor=descriptor,
        )
        self.artifacts.append(artifact)
        if capture_images:
            self.images.extend(extract_images_from_tool_content(result))

    def append_exception(
        self,
        exc: Exception,
        *,
        tool_call_id: str | None,
        tool_name: str,
        tool_args: Any,
    ) -> None:
        # Raised around the call, possibly after it: rendering its result, say.
        model_content, artifact_detail = build_tool_error_payloads(
            classify_tool_error(exc, tool_name=tool_name, timeout_seconds=None, attempts=1),
            tool_name=tool_name,
            exception=exc,
            policy_retry_allowed=False,
            effect=FailureEffect.UNKNOWN,
        )
        self.append_error(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            tool_args=tool_args,
            model_content=model_content,
            artifact_detail=artifact_detail,
        )


async def execute_tool_calls(
    *,
    tool_calls: list[Any],
    tool_map: dict[str, Any],
    capture_images: bool = True,
    artifact_max_output_chars: int = 0,
    device_id: str | None = None,
    agent: Any | None = None,
    conversation_id: str | None = None,
    user_id: str | None = None,
    tool_scope: str | None = None,
    hitl_policy: dict[str, Any] | None = None,
    replay_safe: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """
    Execute a list of tool calls and return outputs, artifacts, and images.

    For client tools (those with names starting with CLIENT_TOOL_PREFIX), the
    device_id parameter is used to validate that the tool is being executed
    on its bound device.

    When tool_search is among the tool calls, this function will automatically
    refresh the tool_map after tool_search executes to include newly loaded
    deferred tools. This ensures that tools discovered via tool_search can be
    called in the same turn without a second round-trip.

    Args:
        tool_calls: List of tool call objects to execute
        tool_map: Dict mapping tool names to tool objects (modified in-place if refresh needed)
        capture_images: Whether to extract images from tool results
        artifact_max_output_chars: Optional artifact preview cap (0 preserves the
            full result until the configured blob offload stage).
        device_id: Current device_id for client tool validation
        agent: Optional agent instance for tool map refresh
        conversation_id: Optional conversation ID for tool map refresh
        user_id: Optional user ID for tool map refresh
        hitl_policy: The turn's approval policy, re-applied to a tool that
            recovery binds after the approval gate ran. Defaults to the global
            policy, which is exact for server tools: per-user rules only
            address client tools, whose identity the gate reads from the name.
        replay_safe: False for a write, which the runner must not retry.

    Returns:
        Tuple of (outputs, artifacts, images).

    The list of public rich-item candidates produced during execution is
    attached to each artifact as ``artifact["_rich_item_candidates"]`` so the
    graph layer can lift them into ``context["rich_item_candidates"]`` without
    a separate return-shape change. The key is intentionally prefixed with an
    underscore so existing consumers (renderers, persistence) ignore it.
    """
    results = _ToolCallResults(artifact_max_output_chars=artifact_max_output_chars)
    context = _ToolCallContext(
        tool_map=tool_map,
        approval_policy=_approval_policy(hitl_policy),
        agent=agent,
        conversation_id=conversation_id,
        user_id=user_id,
        device_id=device_id,
        tool_scope=tool_scope,
        client_only_scope=is_client_only_scope(
            device_id=device_id,
            tool_scope=tool_scope,
        ),
    )

    for raw_tool_call in tool_calls:
        tool_call = normalize_tool_call(raw_tool_call)
        tool_name = tool_call.get("name")
        tool_id = tool_call.get("id")
        tool_args = tool_call.get("args", {})
        tool_args = _bind_widget_session_args(tool_name or "", tool_args, conversation_id)

        tool, refusal = await _pre_check_tool_call(tool_call, tool_name, tool_args, context)
        if refusal is None:
            try:
                tool_args = _checked_arguments(tool, tool_args)
            except InvalidToolArgumentsError as exc:
                refusal = _argument_refusal(exc)
        if refusal is not None:
            results.append_refusal(
                refusal,
                tool_call_id=tool_id,
                tool_name=tool_name or "unknown",
                tool_args=tool_args,
            )
            continue

        canonical_tool_name = _source_tool_name(tool, tool_name)
        try:
            (
                result,
                error_detail,
                error_content,
                execution_detail,
            ) = await invoke_tool_with_policy(
                tool,
                tool_args,
                tool_name=tool_name,
                tool_map=tool_map,
                # A tool found only now may be a write its caller took for a read.
                replay_safe=replay_safe and not _declares_mutation(tool),
            )
            if error_detail is not None:
                results.append_error(
                    tool_call_id=tool_id,
                    tool_name=tool_name,
                    tool_args=tool_args,
                    model_content=error_content,
                    artifact_detail=error_detail,
                )
                continue

            results.append_result(
                result,
                canonical_tool_name=canonical_tool_name,
                descriptor_tool=is_server_descriptor_tool(tool),
                server_owned=_is_internal_tool(tool),
                tool_call_id=tool_id,
                tool_name=tool_name,
                tool_args=tool_args,
                execution_detail=execution_detail,
                capture_images=capture_images,
            )

            # Update LRU timestamp for deferred tools on successful execution
            _mark_tool_used_if_deferred(
                tool_name, tool_metadata=getattr(tool, "metadata", None)
            )

            # If this was a tool-loading tool (like tool_search), refresh the
            # tool map to include newly loaded deferred tools. This allows
            # subsequent tool calls in the same batch to use the discovered tools.
            if tool_name in TOOL_LOADING_TOOLS and settings.mcp_tool_search_enabled:
                await _refresh_tool_map_after_search(
                    tool_map=tool_map,
                    agent=agent,
                    conversation_id=conversation_id,
                    user_id=user_id,
                    device_id=device_id,
                    tool_scope=tool_scope,
                )
        except GraphBubbleUp:
            # An interrupt or a parent command travelling out of a tool. It is
            # a control decision, not a failed call, and rendering it as one
            # would drop the pause and let the agent carry on regardless.
            raise
        except Exception as exc:
            results.append_exception(
                exc,
                tool_call_id=tool_id,
                tool_name=tool_name,
                tool_args=tool_args,
            )

    # Offloading commits the full payload to Postgres synchronously (see
    # ToolResultBlobRepository.create). Run it off the event loop thread so a
    # multi-MB commit does not stall every other concurrent request/stream;
    # this function only touches plain dicts and sync repository/service
    # calls, so threading the whole call is safe. Awaiting it keeps the
    # return values below correctly ordered after the in-place mutations.
    await asyncio.to_thread(
        _apply_offload_to_outputs_and_artifacts,
        outputs=results.outputs,
        artifacts=results.artifacts,
        conversation_id=conversation_id,
        user_id=user_id,
    )

    return results.outputs, results.artifacts, results.images
