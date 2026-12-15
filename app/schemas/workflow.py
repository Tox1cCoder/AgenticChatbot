from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.models.enums import PlanLifecycle

#: How a new user turn may answer. ``auto`` lets the router and the specialist's
#: tools decide; ``answer_only`` (Reply only) answers with Chat and no tools, so
#: the answer streams from the model's first token. Resume and Continue never
#: take one: they run under the mode the turn's checkpoint recorded.
ResponseMode = Literal["auto", "answer_only"]


class InterruptDecisionType(str, Enum):
    """Service-facing decision types for handling a tool interrupt."""

    APPROVE = "approve"
    REJECT = "reject"
    EDIT = "edit"
    RESPOND = "respond"


class ToolInterruptRequest(BaseModel):
    """Request details for a tool awaiting human approval."""

    action: str = Field(..., description="Tool name")
    args: dict[str, Any] = Field(..., description="Tool arguments")
    description: str | None = Field(None, description="Description of what the tool will do")
    task_id: str | None = Field(None, description="Task identifier from interrupt mechanism")
    tool_call_id: str | None = Field(None, description="Tool call identifier for resume mapping")
    allowed_decisions: list[str] | None = Field(
        None,
        description="Which decision types are permitted for this tool",
    )


class InterruptDecision(BaseModel):
    """Service-facing decision for handling a tool interrupt."""

    type: InterruptDecisionType = Field(..., description="Type of decision")
    task_id: str | None = Field(None, description="Task ID to apply this decision to")
    tool_call_id: str | None = Field(
        None,
        description="Tool call ID to apply this decision to when the client uses toolCallId.",
    )
    action: str | None = Field(None, description="Tool/action this decision applies to")
    args: dict[str, Any] | None = Field(
        None,
        description="For EDIT: modified arguments. For REJECT: optional feedback message",
    )


class InterruptResponse(BaseModel):
    """Service/API boundary payload for a paused workflow interrupt."""

    interrupt_id: str = Field(..., description="Unique identifier for this interrupt")
    action_requests: list[ToolInterruptRequest] = Field(
        ...,
        description="List of tools awaiting approval",
    )
    thread_id: str = Field(..., description="Conversation thread ID for resuming")
    conversation_id: str = Field(..., description="Conversation ID")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata for the interrupt",
    )


class WorkflowPlanningContext(BaseModel):
    """Service-owned planning context passed into AI workflow execution."""

    planning_mode_enabled: bool = False
    has_existing_plan: bool = False
    current_task: dict[str, Any] | None = None
    tasks: list[dict[str, Any]] = Field(default_factory=list)
    plan_lifecycle: PlanLifecycle | None = None
    rubric_metadata: dict[str, Any] | None = None


class WorkflowExecutionRequest(BaseModel):
    """Service-owned workflow execution request."""

    message: str
    conversation_id: str | None = None
    user_id: str | None = None
    device_id: str | None = None
    thread_id: str | None = None
    persona: str | None = None
    attachments: list[Any] | None = None
    model_request: dict[str, Any] | None = None
    project_scoped: bool = False
    planning: WorkflowPlanningContext = Field(default_factory=WorkflowPlanningContext)
    # Custom agents attached to this conversation, keyed by runtime id
    # ("custom_agent:<uuid>"). Empty when no custom agents are attached, which
    # preserves all existing behavior for conversations without them.
    custom_agents: dict[str, Any] = Field(
        default_factory=dict,
        description="Resolved per-conversation custom agents keyed by runtime id",
    )
    # Stable database message identifiers that flow through the graph so the
    # current user turn can be excluded by ID rather than by tail position,
    # and the final assistant reply can be persisted with a known ID.
    user_message_id: str | None = Field(
        default=None,
        description="DB id of the persisted user message that triggered this execution",
    )
    assistant_message_id: str | None = Field(
        default=None,
        description="Reserved DB id for the assistant message this execution will produce",
    )
    inline_rich_response_v1: bool = Field(
        default=False,
        description=(
            "Capability flag from the API boundary: when true, the client opted "
            "into the inline rich-response v1 contract and the workflow may "
            "surface marker syntax / rich-item inventory to agents."
        ),
    )
    answer_visuals_v1: bool = Field(
        default=False,
        description=(
            "Effective answer-visual capability from the API boundary: when true, "
            "public chat/search answers may author static visuals."
        ),
    )
    source_figures_v1: bool = Field(
        default=False,
        description=(
            "Effective source-figure capability from the API boundary: when true, "
            "public chat/search answers may compose labelled figures."
        ),
    )
    hitl_policy: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Per-turn, per-user human-in-the-loop approval policy resolved server-side "
            "and carried into graph context. None falls back to the global policy."
        ),
    )
    request_id: str | None = Field(
        default=None,
        description=(
            "API correlation ID for this turn. Falls back to the stable user-message ID "
            "so every typed workflow error can carry a request_id."
        ),
    )
    turn_id: str | None = Field(
        default=None,
        description=(
            "Persisted user-message ID identifying this turn. Combined with the "
            "conversation ID it forms the routing-v2 checkpoint thread."
        ),
    )
    response_mode: ResponseMode = Field(
        default="auto",
        description=(
            "Requested answer mode for a new turn. Checkpointed in WorkflowState and "
            "read from there by Resume and Continue."
        ),
    )


class WorkflowResponseMessage(BaseModel):
    """Service-owned assistant message payload returned from the workflow boundary."""

    role: str = Field(default="assistant", description="Workflow message role")
    content: str = Field(default="", description="Rendered assistant content")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Per-message metadata from the workflow runtime",
    )


class WorkflowResponse(BaseModel):
    """Service-owned workflow execution response."""

    agent_type: str = Field(default="chat", description="Agent type that produced the response")
    agent_id: str = Field(default="chat_agent", description="Agent identifier")
    message: WorkflowResponseMessage = Field(default_factory=WorkflowResponseMessage)
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Workflow execution metadata",
    )
    tool_artifacts: list[dict[str, Any]] | None = Field(
        default=None,
        description="Artifacts produced while executing tools",
    )
    error: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Typed WorkflowError payload: code, retriable, request_id, and allowlisted "
            "details. Localized display copy is added by the API layer; this stays "
            "machine-readable and free of English prose."
        ),
    )
    suggested_questions: list[str] | None = Field(
        default=None,
        description="Optional follow-up questions surfaced by the workflow",
    )
