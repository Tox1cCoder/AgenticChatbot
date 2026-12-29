"""What a background turn checks right before it sends a tool call.

An interactive turn proposes a call and sends it moments later, in one process,
while the user watches. A background turn may send it hours later from another
process. By then the call may have run already, the device may be gone or back
under a new connection, and the approval may be for a connection that no longer
exists. So these questions are asked again, in this order, at the last moment:

1. Is there a recorded result? Then that is the answer, and nothing is sent.
2. Is the device there? If not, the turn pauses until the user reconnects it.
3. Is the tool loaded? Tools found by search live in one process's memory.
4. Did a person approve this call, for this very connection, if one has to?
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, NotRequired

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import AgentState
from langchain_core.messages import AIMessage
from langgraph.types import interrupt

from app.ai.client_runtime_tools import CLIENT_TOOL_PREFIX
from app.ai.hitl_config import calls_requiring_approval, live_interrupts
from app.ai.tool_execution import recover_missing_tool
from app.ai.utils import normalize_tool_call, resolve_interrupt_decision_id
from app.core.config import settings
from app.models.generation import DEVICE_PAUSE_REASON

logger = logging.getLogger(__name__)

__all__ = [
    "BackgroundToolGate",
    "DeviceWait",
    "LoadedToolsMiddleware",
    "approved_for_another_connection",
    "pending_device_wait",
    "with_approvals",
]

#: Where an approved call's message carries what was approved: the connection's
#: capability id for each call id, empty for a tool that is not on a device.
APPROVED_CALLS_KEY = "background_approved_calls"

APPROVAL_MISSING_TEXT = (
    "This needs the user's approval, which was not requested for this call. It was "
    "not run. Call the tool again to ask for it."
)
APPROVED_CONNECTION_GONE_TEXT = (
    "The user's device reconnected after this action was approved, so the approval no "
    "longer applies. It was not run. Call the tool again to ask for a new approval."
)

_DEVICE_ORIGINS = frozenset({"client_mcp", "client_skill"})
_SKILL_TOOL_NAMES = frozenset({"activate_skill", "read_skill_resource"})

#: A device that drops its connection usually returns by itself. Pausing at once
#: would ask the user to press a button for every short network failure.
_DEVICE_GRACE_SECONDS = 15.0
_DEVICE_POLL_SECONDS = 0.5


def device_deadline() -> float:
    """Until when to wait for a device that is away, on the loop's clock."""
    return asyncio.get_running_loop().time() + _DEVICE_GRACE_SECONDS


async def returning_device(look: Callable[[], Any], deadline: float) -> Any:
    """The device's connection, or ``None`` when it is still away at ``deadline``.

    A sidecar connects first and reports its tools a moment later, so that report is
    waited for as well. One that never comes is no reason to pause: the device is
    there, and its calls fail with what is known.
    """
    while (session := look()) is None or not session.tool_catalog_version:
        if asyncio.get_running_loop().time() >= deadline:
            return session
        await asyncio.sleep(_DEVICE_POLL_SECONDS)
    return session


class _LoadedToolsState(AgentState):
    loaded_tools: NotRequired[dict[str, Any] | None]


class LoadedToolsMiddleware(AgentMiddleware):
    """Keep the tools found by search in the checkpoint.

    They are otherwise known only to the process that searched, and an approved
    call to one of them may be sent by another.
    """

    state_schema = _LoadedToolsState

    def __init__(self, *, scope: Any) -> None:
        super().__init__()
        self._scope = scope

    async def abefore_model(self, state: Any, runtime: Any = None) -> dict[str, Any] | None:
        self._scope.restore_loaded_tools(state)
        return {"loaded_tools": self._scope.loaded_tools(state)}


def with_approvals(message: AIMessage, decisions: Any, approved: list[dict[str, Any]]) -> AIMessage:
    """``message`` carrying which of its calls were approved, and for which connection."""
    connections = {
        resolve_interrupt_decision_id(decision): str(decision.get("tool_instance_id") or "")
        for decision in _as_list(decisions)
        if isinstance(decision, Mapping)
    }
    stamp = {str(call.get("id")): connections.get(str(call.get("id")), "") for call in approved}
    return message.model_copy(
        update={"additional_kwargs": {**message.additional_kwargs, APPROVED_CALLS_KEY: stamp}}
    )


def approved_for_another_connection(decisions: Any, payload: Mapping[str, Any]) -> bool:
    """Whether a decision was made about a device connection that has been replaced.

    ``payload`` describes the calls as they would run now. A tool that cannot be
    seen at the moment is not asked about again: nobody could tell what it is.
    """
    provenance = (payload.get("metadata") or {}).get("tool_provenance") or {}
    for decision in _as_list(decisions):
        if not isinstance(decision, Mapping) or decision.get("type") not in ("approve", "edit"):
            continue
        current = provenance.get(resolve_interrupt_decision_id(decision)) or {}
        instance = str(current.get("tool_instance_id") or "")
        if instance and instance != str(decision.get("tool_instance_id") or ""):
            return True
    return False


def _as_list(decisions: Any) -> list[Any]:
    return decisions if isinstance(decisions, list) else [decisions]


class BackgroundToolGate:
    """Makes one call ready to be sent, or says why it may not be."""

    def __init__(
        self,
        *,
        scope: Any,
        tool_factory: Callable[[], Awaitable[list[Any]]],
        hitl_policy: dict[str, Any],
        mcp_manager: Callable[[], Awaitable[Any]],
    ) -> None:
        self._scope = scope
        self._tool_factory = tool_factory
        self._policy = hitl_policy
        self._mcp_manager = mcp_manager

    async def prepare(self, state: Any, call: dict[str, Any]) -> str | None:
        """Return the refusal the model should read, or ``None`` when it may be sent."""
        self._scope.restore_loaded_tools(state)
        name = str(call.get("name") or "")
        tool_map = await self._scope.tool_map()
        if self._needs_device(call, tool_map.get(name)):
            await self._wait_for_device(call)
            self._scope.restore_loaded_tools(state)
            if self._is_outdated(tool_map.get(name)):
                self._scope.rebind(list(await self._tool_factory() or []))
                tool_map = await self._scope.tool_map()
        if name not in tool_map:
            await recover_missing_tool(
                tool_name=name,
                tool_map=tool_map,
                agent=self._scope.agent,
                conversation_id=self._scope.conversation_id,
                user_id=self._scope.user_id,
                device_id=self._scope.device_id,
            )
        return await self._approval_refusal(state, call, tool_map)

    def lost_device(self, call: dict[str, Any], tool: Any) -> bool:
        """Whether the connection ``tool`` was bound to is no longer the current one."""
        return self._needs_device(call, tool) and self._is_outdated(tool)

    # -- the device ------------------------------------------------------------

    def _needs_device(self, call: dict[str, Any], tool: Any) -> bool:
        if not self._scope.device_id or not settings.enable_client_runtime_bridge:
            return False
        name = str(call.get("name") or "")
        return (
            name.startswith(CLIENT_TOOL_PREFIX)
            or name in _SKILL_TOOL_NAMES
            or _metadata(tool).get("tool_origin") in _DEVICE_ORIGINS
        )

    def _is_outdated(self, tool: Any) -> bool:
        session = self._scope.device_session()
        if session is None or tool is None:
            return True
        metadata = _metadata(tool)
        if "catalog_version" not in metadata:
            # The skill tools: made for a connection, not for its catalog.
            return metadata.get("bound_session_id") != session.session_id
        return (metadata.get("session_id"), metadata["catalog_version"]) != (
            session.session_id,
            session.tool_catalog_version,
        )

    async def _wait_for_device(self, call: dict[str, Any]) -> None:
        """Return once the device is connected, pausing the turn if it stays away."""
        deadline = device_deadline()
        while await returning_device(self._scope.device_session, deadline) is None:
            # In a loop, because an answered interrupt returns the same answer
            # each time this call is replayed, whether or not a device is there.
            interrupt(device_pause(self._scope.device_id, call))

    # -- the approval ----------------------------------------------------------

    async def _approval_refusal(
        self, state: Any, call: dict[str, Any], tool_map: dict[str, Any]
    ) -> str | None:
        gated = calls_requiring_approval(
            [call], policy=self._policy, tool_map=tool_map, mcp_manager=await self._mcp_manager()
        )
        if not gated:
            return None
        approved = _approved_calls(state, call).get(str(call.get("id") or ""))
        if approved is None:
            return APPROVAL_MISSING_TEXT
        tool = tool_map.get(call.get("name"))
        if self._needs_device(call, tool) and approved != str(
            _metadata(tool).get("tool_instance_id") or ""
        ):
            return APPROVED_CONNECTION_GONE_TEXT
        return None


def device_pause(device_id: str, call: Mapping[str, Any]) -> dict[str, Any]:
    """What a turn waiting for a device says it is waiting for. Never the arguments."""
    return {
        "type": DEVICE_PAUSE_REASON,
        "device_id": str(device_id),
        "tool_name": str(call.get("name") or ""),
        "tool_call_id": str(call.get("id") or ""),
    }


@dataclass(frozen=True)
class DeviceWait:
    """A turn stopped until the user reconnects one device."""

    device_id: str
    #: Empty for a turn that could not even start.
    interrupt_ids: tuple[str, ...] = ()
    tool_names: tuple[str, ...] = ()


def pending_device_wait(snapshot: Any) -> DeviceWait | None:
    """The device a paused graph waits for, with every interrupt that asks for it."""
    waiting = [
        (str(item.id), item.value)
        for item in live_interrupts(snapshot)
        if isinstance(item.value, Mapping) and item.value.get("type") == DEVICE_PAUSE_REASON
    ]
    if not waiting:
        return None
    return DeviceWait(
        device_id=str(waiting[0][1].get("device_id") or ""),
        interrupt_ids=tuple(dict.fromkeys(interrupt_id for interrupt_id, _ in waiting)),
        tool_names=tuple(dict.fromkeys(str(value.get("tool_name")) for _, value in waiting)),
    )


def _metadata(tool: Any) -> dict[str, Any]:
    metadata = getattr(tool, "metadata", None)
    return metadata if isinstance(metadata, dict) else {}


def _approved_calls(state: Any, call: Mapping[str, Any]) -> Mapping[str, Any]:
    call_id = str(call.get("id") or "")
    messages = state.get("messages") if isinstance(state, Mapping) else None
    for message in reversed(messages or []):
        if isinstance(message, AIMessage) and any(
            str(normalize_tool_call(item).get("id") or "") == call_id
            for item in message.tool_calls
        ):
            stamp = message.additional_kwargs.get(APPROVED_CALLS_KEY)
            return stamp if isinstance(stamp, Mapping) else {}
    return {}
