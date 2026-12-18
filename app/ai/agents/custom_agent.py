"""CustomAgent — a thin BaseAgent adapter driven by an AgentRuntimeSpec.

Runtime identity (``custom_agent:<uuid>``) and model identity (the generic
``custom`` key) are kept separate: the runtime id keys tool/deferred state,
streaming metadata, and the response ``agent_id``, while ``custom`` only drives
model resolution. The per-agent provider/model/temperature come from the spec's
``model_request`` override.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from langchain_core.tools import BaseTool

from ...core.config import settings
from ...interfaces.runtime_model_resolver_interface import IRuntimeModelResolver
from ...services.custom_agent_capability_resolver import (
    resolve_custom_agent_capabilities,
)
from ..client_runtime_tools import get_active_client_runtime_session
from ..custom_agent_runtime import (
    AgentRuntimeSpec,
    filter_tools_for_custom_agent,
)
from ..deferred_tool_binding import (
    get_deferred_tools_for_binding,
    loaded_client_tools_for_binding,
    should_use_deferred_loading,
)
from ..hand_off_tool import create_hand_off_tool
from ..schemas import AgentType
from ..skill_resolver import list_resolved_skills
from ..skills_tool import create_activate_skill_tool, create_read_skill_resource_tool
from ..tool_scope import is_client_only_scope
from ..tool_search_tool import create_tool_search_tool_for_custom_agent
from ..tool_selection import ToolLoadingPolicy, loading_policy
from .base_agent import BaseAgent, has_tool_context

if TYPE_CHECKING:
    from ...usage.recorder import ModelUsageRecorder
    from ..workflow.specialists import SpecialistDefinition

CUSTOM_MODEL_AGENT_KEY = "custom"


class CustomAgent(BaseAgent):
    """Adapter exposing a persisted custom agent as a graph-invocable agent."""

    def __init__(
        self,
        spec: AgentRuntimeSpec,
        runtime_model_resolver: IRuntimeModelResolver | None = None,
        recorder: ModelUsageRecorder | None = None,
    ):
        # The base initializer reads ``agent_id`` (from the spec) when default
        # Gemini setup fails, so the spec must exist first.
        self._spec = spec
        model_request = spec.model_request or {}
        super().__init__(
            model_name=model_request.get("model"),
            agent_config_key=CUSTOM_MODEL_AGENT_KEY,
            runtime_model_resolver=runtime_model_resolver,
            recorder=recorder,
        )
        # Deferred/loaded tool state is keyed by the runtime id so two custom
        # agents in the same conversation never share loaded tools.
        self.tool_state_key = spec.runtime_agent_id
        self._runtime_warnings: list[str] = []

    # ------------------------------------------------------------- identity

    @property
    def agent_type(self) -> AgentType:
        # Custom responses are CHAT-compatible for existing AgentResponse
        # handling; the real identity lives in agent_id + metadata.
        return AgentType.CHAT

    @property
    def agent_id(self) -> str:
        return self._spec.runtime_agent_id

    @property
    def spec(self) -> AgentRuntimeSpec:
        return self._spec

    def _get_base_system_prompt(self) -> str:
        return self._spec.prompt or ""

    # ------------------------------------------------------- model + prompt

    def _resolve_model_request(self, model_request: dict[str, Any] | None) -> dict[str, Any] | None:
        # Custom agents always resolve to their own saved provider/model,
        # independent of any incoming per-base-agent model_request map.
        return self._spec.model_request

    def _build_skills_suffix(
        self,
        *,
        user_id: str | None = None,
        device_id: str | None = None,
        allowed_skill_refs: list[dict[str, Any]] | None = None,
    ) -> str:
        # Always restrict to this agent's selected skills.
        return super()._build_skills_suffix(
            user_id=user_id,
            device_id=device_id,
            allowed_skill_refs=self._spec.allowed_skill_refs,
        )

    def _build_system_prompt(
        self,
        persona: str | None,
        has_tool_context: bool,
        **kwargs: Any,
    ) -> str:
        prompt = super()._build_system_prompt(
            persona,
            has_tool_context,
            **kwargs,
        )
        if not self._runtime_warnings:
            return prompt
        warnings = "\n".join(f"- {warning}" for warning in self._runtime_warnings)
        return (
            f"{prompt}\n\nDEVICE CAPABILITY NOTICE:\n{warnings}\n"
            "Continue with available capabilities. "
            "Do not claim a missing tool or skill was used."
        )

    def _build_delegation_suffix(self, target_descriptions: dict[str, str] | None = None) -> str:
        # Custom agents always render targets from their own spec (built by the
        # graph). ``target_descriptions`` is accepted for signature parity with
        # the base prompt builder and intentionally ignored.
        if not self._spec.allowed_handoff_targets:
            return ""

        lines: list[str] = []
        for target in self._spec.allowed_handoff_targets:
            description = self._spec.handoff_target_descriptions.get(target)
            lines.append(f"- {target}" + (f": {description}" if description else ""))

        return (
            "\n\nINTER-AGENT DELEGATION:\n"
            "Your toolset is intentionally limited. You also have a `hand_off` tool that "
            "transfers the conversation to a more capable agent.\n"
            "Hand off when the request — or a distinct part of it — needs a tool or "
            "capability you do not have, or when you are not making progress with your "
            "own tools. Do not keep retrying the same tool calls to force work that is "
            "outside your toolset; delegate it to the best-suited target instead. "
            "Choose the target whose capabilities match the work. Do not delegate if "
            "no listed target is more capable "
            "than you for the request.\n"
            "Available targets:\n" + "\n".join(lines)
        )

    # ------------------------------------------------------------- metadata

    def set_runtime_warnings(self, warnings: list[str]) -> None:
        """Record warnings (e.g. unavailable selected tools/skills) for metadata."""
        self._runtime_warnings = list(warnings or [])

    def _augment_response_metadata(self, metadata: dict[str, Any]) -> None:
        # Compatibility fields consumed by the final metadata normalizer.
        # Persisted assistant messages should prefer message_metadata["agent"].
        metadata["runtime_agent_id"] = self._spec.runtime_agent_id
        metadata["custom_agent_id"] = (
            str(self._spec.custom_agent_id) if self._spec.custom_agent_id else None
        )
        metadata["custom_agent_name"] = self._spec.display_name
        if self._runtime_warnings:
            metadata["custom_agent_warnings"] = list(self._runtime_warnings)

    # ---------------------------------------------------- restricted tools

    def _get_tools_for_binding(
        self,
        conversation_id: str | None = None,
        internal_tools: list[BaseTool] | None = None,
        user_id: str | None = None,
        device_id: str | None = None,
        tool_scope: str | None = None,
        include_hand_off: bool | None = None,
        excluded_tool_names: set[str] | frozenset[str] | None = None,
    ) -> list[BaseTool]:
        """Bind exactly the restricted toolset (same set used for execution).

        In deferred mode, selected external tools are only bound after
        ``tool_search`` loads them for this conversation. The persisted
        ``tool_refs`` remain an allowlist, not a direct binding list.
        Restricted internal tools (tool_search, activate_skill, handoff) are
        always included. Unavailable selected client tools surface as
        response-metadata warnings.
        """
        server_candidates: list[BaseTool] = (
            []
            if is_client_only_scope(device_id=device_id, tool_scope=tool_scope)
            else list(self.tools or [])
        )
        if not (settings.enable_client_runtime_bridge and not device_id):
            remote_tools = self._get_client_runtime_tools(user_id=user_id, device_id=device_id)
        else:
            remote_tools = []

        # Rebase the agent's persisted client-tool refs onto the device's current
        # live tools so a sidecar reconnect/resync (which rotates session_id /
        # catalog_version / tool_instance_id) does not strand the agent's own
        # selected tools. The strict matcher stays unchanged — it just compares
        # against current-session refs. No-op for server-only agents or when no
        # device is connected.
        spec, resolution_warnings = self._request_spec(
            user_id=user_id,
            device_id=device_id,
            live_tools=remote_tools,
        )

        _, availability_warnings = filter_tools_for_custom_agent(
            [*server_candidates, *remote_tools],
            spec,
            request_device_id=device_id,
        )

        if should_use_deferred_loading(self.agent_config_key):
            external_candidates: list[BaseTool] = []
            if conversation_id and server_candidates and self.mcp_manager:
                external_candidates.extend(
                    get_deferred_tools_for_binding(
                        conversation_id=conversation_id,
                        agent_key=self.tool_state_key,
                        mcp_manager=self.mcp_manager,
                        all_tools=server_candidates,
                    )
                )

            if conversation_id and remote_tools:
                active_session = get_active_client_runtime_session(
                    user_id=user_id,
                    device_id=device_id,
                )
                external_candidates.extend(
                    loaded_client_tools_for_binding(
                        remote_tools,
                        conversation_id=conversation_id,
                        agent_key=self.tool_state_key,
                        user_id=user_id,
                        device_id=device_id,
                        session_id=(
                            active_session.session_id if active_session is not None else None
                        ),
                    )
                )
            external, _ = filter_tools_for_custom_agent(
                external_candidates,
                spec,
                request_device_id=device_id,
            )
            warnings = availability_warnings
        else:
            external, warnings = filter_tools_for_custom_agent(
                [*server_candidates, *remote_tools],
                spec,
                request_device_id=device_id,
            )
        self.set_runtime_warnings(list(dict.fromkeys([*resolution_warnings, *warnings])))

        tools: list[BaseTool] = list(
            self.restricted_internal_tools(user_id=user_id, device_id=device_id, spec=spec)
        )
        for tool in internal_tools or []:
            tools.append(tool)
        tools.extend(external)

        excluded = set(excluded_tool_names or ())
        seen: set[str] = set()
        deduped: list[BaseTool] = []
        for tool in tools:
            name = getattr(tool, "name", None)
            if name in excluded or name in seen:
                continue
            seen.add(name)
            deduped.append(tool)
        return deduped

    def _request_spec(
        self,
        *,
        user_id: str | None,
        device_id: str | None,
        live_tools: list[BaseTool],
    ) -> tuple[AgentRuntimeSpec, list[str]]:
        """Resolve MCP tools and skills together for this request.

        Returns ``(spec, warnings)`` where the spec's ``allowed_client_tool_refs``
        contains only the live, current-session refs (missing refs never enter the
        runtime allowlist) and ``warnings`` names each missing local capability once.
        The caller supplies tools from ``request_device_id`` and the resolver
        independently enforces that device boundary — no all-user device lookup.
        """
        active_session = get_active_client_runtime_session(
            user_id=user_id,
            device_id=device_id,
        )
        device_ready = bool(
            active_session is not None
            and getattr(active_session, "tool_catalog_version", 0) > 0
            and getattr(active_session, "skill_catalog_version", 0) > 0
        )
        resolution = resolve_custom_agent_capabilities(
            selected_tool_refs=self._spec.allowed_client_tool_refs,
            selected_skill_refs=self._spec.allowed_skill_refs,
            live_tool_refs=live_tools,
            live_skill_refs=list_resolved_skills(user_id=user_id, device_id=device_id),
            request_device_id=str(device_id) if device_id else None,
            device_available=device_ready,
        )
        spec = self._spec.model_copy(
            update={"allowed_client_tool_refs": resolution.resolved_client_tool_refs}
        )
        return spec, resolution.warnings

    def deferred_loading_policy(
        self,
        *,
        user_id: str | None,
        device_id: str | None,
        excluded_tool_names: set[str] | frozenset[str] | None = None,
    ) -> ToolLoadingPolicy:
        """The policy of this request's resolved spec, without touching ``self._spec``."""
        spec, _ = self._request_spec(
            user_id=user_id,
            device_id=device_id,
            live_tools=self._get_client_runtime_tools(user_id=user_id, device_id=device_id),
        )
        policy = custom_agent_loading_policy(spec)
        if not excluded_tool_names:
            return policy
        return dataclasses.replace(
            policy, excluded_tool_names=policy.excluded_tool_names | frozenset(excluded_tool_names)
        )

    def restricted_internal_tools(
        self,
        *,
        user_id: str | None,
        device_id: str | None,
        spec: AgentRuntimeSpec | None = None,
    ) -> list[Any]:
        """Internal tools every custom agent gets: restricted tool_search + skills.

        The dynamic ``hand_off`` tool is injected by the graph (Task 10) from the
        spec's allowed targets; external client tools are appended after exact
        filtering by the graph's tool node (Task 9). ``spec`` lets the caller pass
        a session-rebased spec so the restricted ``tool_search`` allowlist tracks
        the current session's client tool instances; it defaults to the persisted
        spec for standalone callers.
        """
        spec = spec or self._spec
        tools: list[Any] = [create_tool_search_tool_for_custom_agent(spec)]
        # Both or neither, and only when one of this agent's skills is reachable
        # now: advertising a reader with nothing to read invites calls that fail.
        if list_resolved_skills(
            user_id=user_id, device_id=device_id, allowed_skill_refs=spec.allowed_skill_refs
        ):
            tools.extend(
                [
                    create_activate_skill_tool(
                        user_id=user_id,
                        device_id=device_id,
                        allowed_skill_refs=spec.allowed_skill_refs,
                        loading_policy=custom_agent_loading_policy(spec),
                    ),
                    # Same allowlist as activation: reading a skill's files must not be
                    # a way around a restriction that applies to loading the skill.
                    create_read_skill_resource_tool(
                        user_id=user_id,
                        device_id=device_id,
                        allowed_skill_refs=spec.allowed_skill_refs,
                    ),
                ]
            )
        # Dynamic hand_off scoped to this agent's valid targets (base + other
        # attached custom agents). Same tool object the graph re-validates.
        if spec.allowed_handoff_targets:
            tools.append(
                create_hand_off_tool(
                    source_agent_id=spec.runtime_agent_id,
                    allowed_targets=spec.allowed_handoff_targets,
                    target_descriptions=spec.handoff_target_descriptions,
                )
            )
        return tools


def custom_agent_loading_policy(spec: AgentRuntimeSpec) -> ToolLoadingPolicy:
    """The loading policy of one request's resolved spec, shared with its tool_search."""
    return loading_policy(
        server_allowlist=spec.server_tool_search_allowlist(),
        client_allowlist=spec.client_tool_search_allowlist(),
    )


def build_custom_specialist_definition(agent: CustomAgent) -> SpecialistDefinition:
    """Declare one attached custom agent as a per-invocation specialist.

    Built fresh from the live attachment on every turn, so an edited
    configuration applies immediately and a detached agent stops being
    reachable.
    """
    from ..workflow.specialists import SpecialistDefinition

    async def system_prompt_factory(request) -> str:
        return agent._build_system_prompt(
            request.persona,
            has_tool_context(request.messages),
            user_id=request.user_id,
            device_id=request.device_id,
            **request.extras.get("system_prompt_kwargs", {}),
        )

    async def tool_factory(request) -> list:
        if request.extras.get("disable_tools"):
            # A forced final response must not be able to call another tool.
            return []
        await agent._init_tools()
        return agent._get_tools_for_binding(
            conversation_id=request.conversation_id,
            internal_tools=request.extras.get("internal_tools"),
            user_id=request.user_id,
            device_id=request.device_id,
            include_hand_off=request.extras.get("include_hand_off"),
            excluded_tool_names=request.extras.get("excluded_tool_names"),
        )

    return SpecialistDefinition(
        agent_id=agent.agent_id,
        agent_type=agent.agent_type,
        model_config_key=CUSTOM_MODEL_AGENT_KEY,
        system_prompt_factory=system_prompt_factory,
        tool_factory=tool_factory,
        agent=agent,
        output_policy_ids=("public_content", "artifact_provenance", "tool_message_pairing"),
    )
