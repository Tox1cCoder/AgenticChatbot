"""
Skills Tool – progressive disclosure for the skills system.

Instead of dumping every active skill's full Markdown body into the system
prompt, only skill *names* and *descriptions* are injected.  The LLM can
then call ``activate_skill`` to load the full instructions for any skill
it deems relevant to the current conversation.

This mirrors the deferred-tool-loading pattern used for MCP tools:
small summary upfront, full content on demand.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import settings
from app.core.mcp_adapter_utils import FailedToolContent, failed_text
from app.services.client_device_service import ClientDeviceService

from .client_runtime_errors import client_runtime_error_from_response, not_sent
from .client_runtime_tools import client_dispatch_timeouts, get_exposed_client_tool_name
from .skill_resolver import (
    get_available_skill_summaries as get_resolved_skill_summaries,
)
from .skill_resolver import (
    get_bound_device_session,
)
from .skill_resolver import (
    resolve_skill_reference as resolve_runtime_skill_reference,
)
from .tool_context import get_tool_context
from .tool_selection import (
    REASON_CLIENT_CHANGED,
    ToolLoadingPolicy,
    acquire_tool_catalog_snapshot,
    load_selection,
    resolve_selection,
)

logger = logging.getLogger(__name__)


# ── Pydantic schemas ────────────────────────────────────────────────


class ActivateSkillInput(BaseModel):
    """Input schema for the activate_skill tool."""

    skill_name: str = Field(
        min_length=1,
        max_length=200,
        description=(
            "The exact name of the skill to load (as shown in the "
            "Available Skills list in your system prompt)."
        ),
    )


class ReadSkillResourceInput(BaseModel):
    """Input schema for the read_skill_resource tool."""

    model_config = ConfigDict(str_strip_whitespace=True)

    skill_name: str = Field(
        min_length=1,
        max_length=200,
        description="The exact name of the skill that owns the file.",
    )
    resource_path: str = Field(
        min_length=1,
        max_length=500,
        description=(
            "Path of the file to read, exactly as listed in that skill's "
            "activation output, relative to the skill's own folder "
            "(for example 'references/api.md')."
        ),
    )


def get_available_skill_summaries(
    *,
    user_id: str | None,
    device_id: str | None,
    allowed_skill_refs: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return prompt-safe skill summaries for the active execution scope.

    ``allowed_skill_refs`` (custom agents) restricts the result to selected
    skills; None preserves base-agent behavior (all skills visible).
    """
    return get_resolved_skill_summaries(
        user_id=user_id, device_id=device_id, allowed_skill_refs=allowed_skill_refs
    )


# ── Tool factory ────────────────────────────────────────────────────


def create_activate_skill_tool(
    *,
    user_id: str | None,
    device_id: str | None,
    allowed_skill_refs: list[dict[str, Any]] | None = None,
    loading_policy: ToolLoadingPolicy | None = None,
):
    """
    Create the ``activate_skill`` tool that the LLM can call to load
    the full instructions for a specific skill.

    Skill content is fetched from the currently connected client device
    over the runtime bridge so the canonical backend does not need direct
    access to client-local skill files.

    When ``allowed_skill_refs`` is provided (custom agents), only skills in
    that allowlist can be resolved and activated; any other name is rejected.
    A successful activation loads the skill's command tool through the shared
    deferred loader under ``loading_policy`` — the same policy the agent's
    ``tool_search`` uses — so the command is callable without a search.
    """
    policy = loading_policy or ToolLoadingPolicy()

    session = get_bound_device_session(user_id=user_id, device_id=device_id)
    bound_user_id = str(session.user_id) if session is not None else str(user_id or "")
    bound_device_id = str(session.device_id) if session is not None else str(device_id or "")
    bound_session_id = session.session_id if session is not None else None

    @tool(args_schema=ActivateSkillInput)
    async def activate_skill(skill_name: str) -> str | FailedToolContent:
        """Load the full instructions for a skill by name.

        Use this when you determine that a skill's guidelines are relevant
        to the current user request.  The returned text contains the
        complete instructions you should follow for that skill.
        """
        binding = _bind_skill_call(
            skill_name=skill_name,
            bound_user_id=bound_user_id,
            bound_device_id=bound_device_id,
            bound_session_id=bound_session_id,
            allowed_skill_refs=allowed_skill_refs,
            wrong_device_error=(
                "Error: client-side skill activation was requested for a different device "
                "session than the active run."
            ),
        )
        if isinstance(binding, FailedToolContent):
            return binding
        resolved_skill, session, expected_session_id = binding

        # Captured before dispatch: a reconnect while the skill activates must
        # not let the old command name be read from the new session.
        qualified_id = f"skill::{resolved_skill.name}::run_skill_command"
        command = _CommandBinding(
            exposed_name=get_exposed_client_tool_name(session.tool_catalog or {}, qualified_id),
            qualified_id=qualified_id,
            session_id=session.session_id,
            catalog_version=getattr(session, "tool_catalog_version", None),
        )

        content = await _dispatch_skill_call(
            user_id=bound_user_id,
            device_id=bound_device_id,
            tool_name="activate_skill",
            qualified_tool_id="client_skill::activate",
            arguments={"skill_name": resolved_skill.name},
            bound_session_id=expected_session_id,
        )
        if not command.exposed_name:
            return content
        guidance = await _load_command(
            command,
            policy=policy,
            user_id=bound_user_id,
            device_id=bound_device_id,
        )
        return f"{content}\n\n── Command tool ──\n{guidance}"

    activate_skill.metadata = {
        "tool_origin": "client_skill",
        "qualified_tool_id": "client_skill::activate",
        "source_tool_name": "activate_skill",
        "bound_session_id": bound_session_id,
    }
    return activate_skill


@dataclasses.dataclass(frozen=True)
class _CommandBinding:
    """A skill's command tool as the activation's own session named it."""

    exposed_name: str | None
    qualified_id: str
    session_id: str
    catalog_version: int | None


def _argv_guidance(command: _CommandBinding) -> str:
    return (
        "Call it with an argv array; do not call the internal qualified id "
        f"`{command.qualified_id}` directly."
    )


async def _load_command(
    command: _CommandBinding,
    *,
    policy: ToolLoadingPolicy,
    user_id: str,
    device_id: str,
) -> str:
    """Load the activated skill's command; return what the model may now rely on.

    Claims a load only when the shared loader confirms it. A command that moved
    to a new session or catalog gets refresh guidance instead of a stale name.
    """
    name = command.exposed_name
    if not settings.mcp_tool_search_enabled:
        return f"The command tool `{name}` is available. {_argv_guidance(command)}"

    ctx = get_tool_context()
    ctx = dataclasses.replace(
        ctx, user_id=ctx.user_id or user_id or None, device_id=ctx.device_id or device_id or None
    )
    snapshot = await acquire_tool_catalog_snapshot(ctx=ctx, policy=policy)
    if (snapshot.client_session_id, snapshot.client_catalog_version) != (
        command.session_id,
        command.catalog_version,
    ):
        return _REFRESH_GUIDANCE

    selection = resolve_selection([name], snapshot=snapshot, policy=policy)
    if not selection.results:
        return (
            f"The skill's command tool `{name}` is not available in this context, so "
            "its commands cannot be run here."
        )
    try:
        loaded = await load_selection(selection, snapshot=snapshot, ctx=ctx, policy=policy)
    except ValueError as exc:
        return f"The command tool `{name}` could not be loaded: {exc}"
    if name in loaded:
        return f"The command tool {name} is loaded for this session. {_argv_guidance(command)}"
    if selection.results[0].get("unavailable_reason") == REASON_CLIENT_CHANGED:
        return _REFRESH_GUIDANCE
    return (
        f"The command tool `{name}` could not be loaded for this request, so it "
        "cannot be called in this turn."
    )


_REFRESH_GUIDANCE = (
    "The device's tools changed while the skill was activating, so its command tool "
    "needs refreshing. Ask the user to resend the request to use the refreshed tools."
)


def create_read_skill_resource_tool(
    *,
    user_id: str | None,
    device_id: str | None,
    allowed_skill_refs: list[dict[str, Any]] | None = None,
):
    """Create the ``read_skill_resource`` tool.

    The counterpart to activation. A skill in the current convention keeps its
    ``SKILL.md`` short and points at companion documents for the parts that only
    sometimes apply; activation lists those files and this fetches one. Without
    it an author's only option is to inline everything, spending context on
    material that is usually irrelevant.

    Resolution, device binding, and the custom-agent allowlist are identical to
    activation on purpose: a file read must not be a way around a restriction
    that applies to loading the same skill.
    """

    session = get_bound_device_session(user_id=user_id, device_id=device_id)
    bound_user_id = str(session.user_id) if session is not None else str(user_id or "")
    bound_device_id = str(session.device_id) if session is not None else str(device_id or "")
    bound_session_id = session.session_id if session is not None else None

    @tool(args_schema=ReadSkillResourceInput)
    async def read_skill_resource(
        skill_name: str, resource_path: str
    ) -> str | FailedToolContent:
        """Read one file bundled with a skill, by its exact listed path.

        Use this when a skill you have activated tells you to consult one of its
        own files. Only paths listed in that skill's activation output are
        readable, and only from that skill's folder.
        """
        binding = _bind_skill_call(
            skill_name=skill_name,
            bound_user_id=bound_user_id,
            bound_device_id=bound_device_id,
            bound_session_id=bound_session_id,
            allowed_skill_refs=allowed_skill_refs,
            wrong_device_error=(
                "Error: a skill file was requested for a different device session "
                "than the active run."
            ),
        )
        if isinstance(binding, FailedToolContent):
            return binding
        resolved_skill, _session, expected_session_id = binding

        return await _dispatch_skill_call(
            user_id=bound_user_id,
            device_id=bound_device_id,
            tool_name="read_skill_resource",
            qualified_tool_id="client_skill::read_resource",
            arguments={
                "skill_name": resolved_skill.name,
                "resource_path": resource_path,
            },
            bound_session_id=expected_session_id,
        )

    read_skill_resource.metadata = {
        "tool_origin": "client_skill",
        "qualified_tool_id": "client_skill::read_resource",
        "source_tool_name": "read_skill_resource",
        "bound_session_id": bound_session_id,
    }
    return read_skill_resource


def _bind_skill_call(
    *,
    skill_name: str,
    bound_user_id: str,
    bound_device_id: str,
    bound_session_id: str | None,
    allowed_skill_refs: list[dict[str, Any]] | None,
    wrong_device_error: str,
) -> tuple[Any, Any, str | None] | FailedToolContent:
    """Resolve a skill and re-check its device binding at call time.

    Returns ``(skill, session, expected_session_id)`` or the model-facing error.
    Shared by activation and resource reads so a file read can never skip a
    check that loading the same skill would apply.
    """
    resolved_skill, resolution_error = resolve_runtime_skill_reference(
        skill_name=skill_name,
        user_id=bound_user_id,
        device_id=bound_device_id,
        allowed_skill_refs=allowed_skill_refs,
    )
    if resolution_error:
        return failed_text(resolution_error)
    if resolved_skill is None:
        return failed_text("Error: skill resolution failed.")

    ctx = get_tool_context()
    context_device_id = str(ctx.device_id or bound_device_id or "")
    if bound_device_id and context_device_id and context_device_id != bound_device_id:
        return failed_text(wrong_device_error)

    session = get_bound_device_session(user_id=bound_user_id, device_id=bound_device_id)
    if session is None:
        return not_sent(
            "Error: client-side skills are not available because the device is disconnected."
        )

    expected_session_id = resolved_skill.bound_session_id or bound_session_id
    if expected_session_id and session.session_id != expected_session_id:
        return not_sent(
            "Error: the client device session changed after skills were bound. "
            "Retry from the active device session."
        )
    return resolved_skill, session, expected_session_id


async def _dispatch_skill_call(
    *,
    user_id: str,
    device_id: str,
    tool_name: str,
    qualified_tool_id: str,
    arguments: dict[str, Any],
    bound_session_id: str | None,
) -> str:
    execution_timeout_seconds, response_timeout_seconds = client_dispatch_timeouts()
    response = await ClientDeviceService.dispatch_tool_call(
        user_id=user_id,
        device_id=device_id,
        tool_name=tool_name,
        qualified_tool_id=qualified_tool_id,
        arguments=arguments,
        execution_timeout_seconds=execution_timeout_seconds,
        response_timeout_seconds=response_timeout_seconds,
        bound_session_id=bound_session_id,
    )

    if not response.get("success", False):
        raise client_runtime_error_from_response(response)

    result = response.get("result")
    if isinstance(result, str):
        return result
    if isinstance(result, dict) and isinstance(result.get("content"), str):
        return str(result["content"])
    return json.dumps(result, indent=2, ensure_ascii=False, default=str)
