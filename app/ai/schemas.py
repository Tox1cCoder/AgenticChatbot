from enum import Enum
from typing import Annotated, Any, Literal, NotRequired, Self, TypedDict, cast

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.enums import PlanLifecycle


class AgentType(str, Enum):
    CHAT = "chat"
    RAG = "rag"
    SEARCH = "search"
    IMAGE_GENERATOR = "image_generator"
    PLANNING = "planning"
    CANVAS = "canvas"


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    MEMORY = "memory"


class InterruptDecisionType(str, Enum):
    """Canonical decision types for handling a tool interrupt."""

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
        None, description="Which decision types are permitted for this tool"
    )


class InterruptDecision(BaseModel):
    """Decision for handling a tool interrupt."""

    type: InterruptDecisionType = Field(..., description="Type of decision")
    task_id: str | None = Field(None, description="Task ID to apply this decision to")
    tool_call_id: str | None = Field(
        None,
        description="Tool call ID to apply this decision to when the client uses toolCallId.",
    )
    action: str | None = Field(None, description="Name of the tool/action this decision applies to")
    args: dict[str, Any] | None = Field(
        None,
        description="For EDIT: modified arguments. For REJECT: optional feedback message",
    )


class InterruptResponse(BaseModel):
    """Response containing interrupt information for human approval."""

    interrupt_id: str = Field(..., description="Unique identifier for this interrupt")
    action_requests: list[ToolInterruptRequest] = Field(
        ..., description="List of tools awaiting approval"
    )
    thread_id: str = Field(..., description="Conversation thread ID for resuming")
    conversation_id: str = Field(..., description="Conversation ID")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata for the interrupt"
    )


class AgentMessage(BaseModel):
    role: MessageRole
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    attachments: list[dict[str, str]] | None = Field(
        default=None,
        description=(
            "Optional image attachments with structure {name: str, mime: str, data: str (base64)}"
        ),
    )
    tool_calls: list[dict[str, Any]] | None = Field(
        default=None,
        description="Optional list of tool calls to be executed",
    )


class AgentResponse(BaseModel):
    agent_type: AgentType
    agent_id: str
    message: AgentMessage
    metadata: dict[str, Any] = Field(default_factory=dict)
    tool_artifacts: list[dict[str, Any]] | None = Field(
        default=None,
        description="Optional list of artifacts produced while executing tools",
    )
    error: str | None = None
    suggested_questions: list[str] | None = Field(
        default=None,
        description="0-3 follow-up question suggestions for continuing the conversation",
    )


class WorkflowPlanningContext(BaseModel):
    planning_mode_enabled: bool = False
    has_existing_plan: bool = False
    current_task: dict[str, Any] | None = None
    tasks: list[dict[str, Any]] = Field(default_factory=list)
    plan_lifecycle: PlanLifecycle | None = None
    rubric_metadata: dict[str, Any] | None = None


class WorkflowExecutionRequest(BaseModel):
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
    # Resolved per-conversation custom agents keyed by runtime id
    # ("custom_agent:<uuid>"). Empty preserves all existing behavior.
    custom_agents: dict[str, Any] = Field(default_factory=dict)
    user_message_id: str | None = None
    assistant_message_id: str | None = None
    inline_rich_response_v1: bool = False
    answer_visuals_v1: bool = False
    source_figures_v1: bool = False
    hitl_policy: dict[str, Any] | None = None
    # routing-v2 turn identity. ``turn_id`` is the persisted user-message ID and
    # ``request_id`` is the API correlation ID when available. The service
    # boundary supplies both; direct runtime callers must pass them explicitly.
    request_id: str | None = None
    turn_id: str | None = None
    # Mirrors the service schema's ``ResponseMode``; omitted means Automatic.
    response_mode: Literal["auto", "answer_only"] = "auto"


class ContinuationSignal(TypedDict, total=False):
    reason: str
    scope: str
    count: int
    limit: int


class GraphContext(TypedDict, total=False):
    attachments: list[Any]
    planning_mode_enabled: bool
    has_existing_plan: bool
    tool_artifacts: list[dict[str, Any]]
    tool_images: list[dict[str, Any]]
    generate_plan_response: bool
    generate_final_summary: bool
    final_summary_generated: bool
    plan_just_modified: bool
    continuation_signal: ContinuationSignal
    pause_reason: str
    continuation_round: int
    continuation_reason: str
    # Legacy inter-agent delegation depth for the pre-v2 handoff path. Lives in
    # turn-scoped context (never top-level state); removed with that path.
    delegation_count: int
    agentic_rag_iteration: int
    consecutive_errors: int
    all_tasks_completed: bool
    tool_provenance: dict[str, dict[str, Any]]
    force_final_response: bool
    tool_budget: dict[str, Any]
    # Planning-mode subagent execution artifacts (debug/UI visibility only;
    # the model still reads dispatch results via the ToolMessage payload).
    subagent_dispatches: list[dict[str, Any]]
    subagent_results: list[dict[str, Any]]
    # Inline rich-response candidate registry. Populated as tool/RAG/native
    # outputs become available; consumed at finalization to materialize the
    # public `rich_items` registry. Turn-scoped, not checkpoint-persisted.
    rich_item_candidates: list[dict[str, Any]]
    rich_items_emitted: list[str]
    # Per-turn capability flag forwarded from the service boundary so workflow
    # nodes can decide whether to surface marker syntax / inventory to agents.
    inline_rich_response_v1: bool
    # Effective answer-visual capability; gates create_answer_visual binding.
    answer_visuals_v1: bool
    # Effective source-figure capability; gates compose_source_figure binding.
    source_figures_v1: bool
    # Per-turn, per-user HITL approval policy (checkpoint-safe plain dict). Read by
    # the gate via ``policy_from_context``; absent/None falls back to the global policy.
    hitl_policy: dict[str, Any]
    # Bounded canvas routing state. Full executable source never enters graph state.
    active_canvas: dict[str, Any]
    canvas_edit_mode: bool
    # Turn-scoped Planning rubric metadata. ``planning_rubric`` mirrors the
    # PlanningRubricAttempt metadata for the most recent graded plan; the
    # ``planning_rubric_feedback`` string drives a forced revision pass when a
    # graph-level ``write_todos`` mutation needs revision.
    planning_rubric: dict[str, Any]
    planning_rubric_feedback: str


class GraphState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    conversation_id: NotRequired[str | None]
    user_id: NotRequired[str | None]
    device_id: NotRequired[str | None]
    active_agent_id: NotRequired[str | None]
    response: NotRequired[AgentResponse | None]
    context: NotRequired[GraphContext]
    # Per-conversation custom agents keyed by runtime id ("custom_agent:<uuid>").
    # Absent/empty for all conversations without attached custom agents.
    custom_agents: NotRequired[dict[str, Any] | None]
    persona: NotRequired[str | None]
    attachments: NotRequired[list[Any] | None]
    iteration_count: NotRequired[int | None]
    pending_tool_calls: NotRequired[list[Any] | None]
    # Multi-provider model configuration
    model_request: NotRequired[dict[str, Any] | None]
    # Task planning context fields
    task_plan_id: NotRequired[str | None]
    current_task: NotRequired[dict[str, Any] | None]
    all_tasks: NotRequired[list[dict[str, Any]] | None]
    planning_mode_enabled: NotRequired[bool | None]
    has_existing_plan: NotRequired[bool | None]
    # Dynamic todo tracking (for write_todos tool)
    todos: NotRequired[list[dict[str, Any]] | None]
    current_task_index: NotRequired[int | None]
    planning_call_count: NotRequired[int | None]
    # Planning phase: "planning" = create/edit only, "executing" = work through tasks
    planning_phase: NotRequired[str | None]
    # Persisted plan lifecycle (draft/ready/executing/paused/completed); None = no plan yet
    plan_lifecycle: NotRequired[PlanLifecycle | None]
    # Stable DB message identifiers for the current turn. ``user_message_id``
    # is the persisted prompt; ``assistant_message_id`` is reserved before
    # generation so the final ``AIMessage`` can carry the same ID that the
    # service later writes to the ``messages`` table.
    user_message_id: NotRequired[str | None]
    assistant_message_id: NotRequired[str | None]
    carried_web_sources: NotRequired[list[dict[str, Any]] | None]
    response_mode: NotRequired[Literal["auto", "answer_only"]]


class GraphStateView:
    """Typed access layer over LangGraph's dict-backed workflow state."""

    def __init__(self, state: GraphState | dict[str, Any] | None):
        self._state = state if isinstance(state, dict) else {}

    def messages(self) -> list[BaseMessage]:
        messages = self._state.get("messages", [])
        return messages if isinstance(messages, list) else []

    def conversation_id(self) -> str | None:
        value = self._state.get("conversation_id")
        return value if isinstance(value, str) or value is None else str(value)

    def user_id(self) -> str | None:
        value = self._state.get("user_id")
        return value if isinstance(value, str) or value is None else str(value)

    def logical_turn_id(self) -> str | None:
        """The turn's stable id, from ``turn_identity`` or the flat key.

        Research accounting is keyed by this (R4). ``turn_identity`` is the
        routing-v2 home for it; the flat ``logical_turn_id`` key is what a
        resumed continuation carries, so both are read.
        """
        identity = self._state.get("turn_identity")
        turn_id = getattr(identity, "turn_id", None)
        if turn_id:
            return str(turn_id)
        if isinstance(identity, dict) and identity.get("turn_id"):
            return str(identity["turn_id"])
        value = self._state.get("logical_turn_id")
        return str(value) if value else None

    def device_id(self) -> str | None:
        value = self._state.get("device_id")
        return value if isinstance(value, str) or value is None else str(value)

    def active_agent_id(self) -> str | None:
        value = self._state.get("active_agent_id")
        return value if isinstance(value, str) or value is None else str(value)

    def custom_agents(self) -> dict[str, Any]:
        value = self._state.get("custom_agents")
        return value if isinstance(value, dict) else {}

    def planning_call_count(self, default: int = 0) -> int:
        budget = self._state.get("execution_budget")
        if isinstance(budget, dict):
            value = budget.get("turn_planning_model_calls")
            if isinstance(value, int) and not isinstance(value, bool):
                return value
        value = self._state.get("planning_call_count")
        return int(value) if isinstance(value, int) else default

    def planning_budget_reached(self) -> bool:
        budget = self._state.get("execution_budget")
        return isinstance(budget, dict) and budget.get("forced_synthesis") is True

    def context(self) -> GraphContext:
        context = self._state.get("context", {})
        if isinstance(context, dict):
            return cast(GraphContext, context)
        return cast(GraphContext, {})

    def context_copy(self) -> GraphContext:
        return cast(GraphContext, dict(self.context()))

    def attachments(self) -> list[Any]:
        attachments = self._state.get("attachments")
        if isinstance(attachments, list):
            return attachments
        context_attachments = self.context().get("attachments")
        return context_attachments if isinstance(context_attachments, list) else []

    def tool_artifacts(self) -> list[dict[str, Any]]:
        value = self.context().get("tool_artifacts")
        return value if isinstance(value, list) else []

    def tool_images(self) -> list[dict[str, Any]]:
        value = self.context().get("tool_images")
        return value if isinstance(value, list) else []

    def continuation_signal(self) -> ContinuationSignal:
        value = self.context().get("continuation_signal")
        if isinstance(value, dict):
            return cast(ContinuationSignal, value)
        return cast(ContinuationSignal, {})


# === Todo Management Schemas for write_todos tool ===


class TodoStatus(str, Enum):
    """Status of a todo item."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    SKIPPED = "skipped"


class TodoAction(str, Enum):
    """Action types for the write_todos tool."""

    SET_TODOS = "set_todos"  # Replace all todos with new list
    ADD_TODO = "add_todo"  # Add a single todo
    UPDATE_TODO = "update_todo"  # Update a todo's description or status
    COMPLETE_TODO = "complete_todo"  # Mark a todo as completed
    REMOVE_TODO = "remove_todo"  # Remove a todo
    START_TODO = "start_todo"  # Mark a todo as in progress


#: How many todos one plan holds.
MAX_TODOS = 50


class TodoItem(BaseModel):
    """Represents a todo item in the planning workflow."""

    model_config = ConfigDict(str_strip_whitespace=True)

    id: str = Field(
        ..., min_length=1, max_length=100, description="Unique identifier for the todo"
    )
    description: str = Field(
        ..., min_length=1, max_length=4000, description="What needs to be done"
    )
    status: TodoStatus = Field(default=TodoStatus.PENDING, description="Current status of the todo")
    order: int = Field(..., description="Order/position in the todo list (0-indexed)")


#: The one field each write_todos action works on.
TODO_OPERANDS: dict[TodoAction, str] = {
    TodoAction.SET_TODOS: "todos",
    TodoAction.ADD_TODO: "todo",
    TodoAction.UPDATE_TODO: "todo",
    TodoAction.COMPLETE_TODO: "todo_id",
    TodoAction.REMOVE_TODO: "todo_id",
    TodoAction.START_TODO: "todo_id",
}


class WriteTodosInput(BaseModel):
    """Input schema for the write_todos tool."""

    action: TodoAction = Field(..., description="The action to perform")
    todos: list[TodoItem] | None = Field(
        None,
        max_length=MAX_TODOS,
        description=(
            "For SET_TODOS: the complete list of todos to set, each with its own id. "
            "An empty list clears the plan."
        ),
    )
    todo: TodoItem | None = Field(None, description="For ADD_TODO, UPDATE_TODO: the todo item")
    todo_id: str | None = Field(
        None,
        max_length=100,
        description="For COMPLETE_TODO, REMOVE_TODO, START_TODO: the ID of the todo to modify",
    )
    reason: str | None = Field(
        None,
        description="Optional reason for the action (e.g., why skipping/completing)",
    )

    @model_validator(mode="after")
    def _has_what_the_action_needs(self) -> Self:
        operand = TODO_OPERANDS[self.action]
        value = getattr(self, operand)
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"{operand} is required for {self.action.value}")
        if operand == "todos" and len({todo.id for todo in value}) < len(value):
            raise ValueError("todos: every id must be unique")
        return self


# === Document Exploration Schemas for search_documents tool ===


class DocumentAction(str, Enum):
    """Action types for the search_documents tool."""

    SCAN_ALL = "scan_all"  # Preview one page of conversation documents
    READ_DOCUMENT = "read_document"  # Read a bounded chunk window
    SEARCH_CHUNKS = "search_chunks"  # Vector search (existing functionality)
    GREP_DOCUMENT = "grep_document"  # Regex search in a bounded chunk window
    LIST_DOCUMENTS = "list_documents"  # List one page of conversation documents
    VIEW_IMAGES = "view_images"  # Get images from a document


#: What each search_documents action cannot run without.
DOCUMENT_OPERANDS: dict[DocumentAction, tuple[str, ...]] = {
    DocumentAction.READ_DOCUMENT: ("document_id",),
    DocumentAction.SEARCH_CHUNKS: ("query",),
    DocumentAction.GREP_DOCUMENT: ("document_id", "pattern"),
    DocumentAction.VIEW_IMAGES: ("document_id",),
}


class SearchDocumentsInput(BaseModel):
    """Input schema for the search_documents tool."""

    action: DocumentAction = Field(..., description="The action to perform")
    document_id: str | None = Field(
        None,
        max_length=300,
        description=(
            "For READ_DOCUMENT, GREP_DOCUMENT, VIEW_IMAGES: target document ID. "
            "For SEARCH_CHUNKS: optional, searches only that document"
        ),
    )
    query: str | None = Field(
        None, max_length=2000, description="For SEARCH_CHUNKS: semantic search query"
    )
    pattern: str | None = Field(
        None, max_length=500, description="For GREP_DOCUMENT: regex pattern to search"
    )
    page: int = Field(default=1, ge=1, description="Page number for SCAN_ALL or LIST_DOCUMENTS")
    page_size: int = Field(
        default=10,
        ge=1,
        le=25,
        description="Documents per page for SCAN_ALL or LIST_DOCUMENTS",
    )
    start_chunk: int = Field(
        default=0,
        ge=0,
        description="First chunk index for READ_DOCUMENT or GREP_DOCUMENT",
    )
    max_chunks: int = Field(
        default=8,
        ge=1,
        le=20,
        description="Maximum chunks for READ_DOCUMENT or GREP_DOCUMENT",
    )
    reason: str | None = Field(None, description="Reasoning for the action (displayed to user)")

    @model_validator(mode="after")
    def _has_what_the_action_needs(self) -> Self:
        missing = [
            name
            for name in DOCUMENT_OPERANDS.get(self.action, ())
            if not (getattr(self, name) or "").strip()
        ]
        if missing:
            raise ValueError(f"{self.action.value} requires {' and '.join(missing)}")
        return self
