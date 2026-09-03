"""One RAG execution and grounding implementation.

Top-level RAG and Planning RAG workers run the *same* compiled graph. Two
implementations were how one path could quietly skip validation, so there is no
inline special case here and no rollout branch that turns grounding off.

Grounding runs for every result, including a retrieval that returned nothing.
Validation reports; it does not rewrite. A zero-evidence answer may ask a
bounded clarifying question, and it may not make a source-backed claim --
enforced by neutralizing any citation the server cannot resolve, not by
replacing the answer after the reader has already seen it.

Evidence identity is server-owned: IDs come from a per-run allocator, and a
duplicate or ambiguous ID fails validation rather than silently selecting the
first match.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import NotRequired, TypedDict

from app.ai.workflow.contracts import WorkerResult
from app.services.rag_grounding import (
    EvidencePack,
    GroundedAnswer,
    GroundedAnswerGate,
    merge_evidence_payloads,
    parse_grounded_answer,
    render_grounded_answer,
)

logger = logging.getLogger(__name__)

__all__ = [
    "EvidenceIdAllocator",
    "RagAgentExecutionRuntime",
    "RagExecutionGraph",
    "RagExecutionRequest",
    "RagExecutionResult",
    "RagGroundingReport",
    "merge_turn_evidence",
]

RagMode = Literal["public", "worker"]
GroundingOutcome = Literal["accepted", "regenerated", "clarification", "abstained"]


class EvidenceIdAllocator:
    """Issues every evidence ID for one RAG run.

    A single allocator per run is what makes an ID mean the same record for the
    whole turn. Reissuing one would let a model cite ``E1`` and get a different
    source than the one validation checked.
    """

    def __init__(self, prefix: str = "E") -> None:
        self._prefix = prefix
        self._next = 1
        self._issued: set[str] = set()

    def allocate(self) -> str:
        evidence_id = f"{self._prefix}{self._next}"
        self._next += 1
        self._issued.add(evidence_id)
        return evidence_id

    def claim(self, evidence_id: str) -> str:
        """Reserve a specific ID, refusing one already issued this run."""
        if evidence_id in self._issued:
            raise ValueError(f"evidence id {evidence_id!r} was already issued this run")
        self._issued.add(evidence_id)
        return evidence_id

    @property
    def issued(self) -> frozenset[str]:
        return frozenset(self._issued)


def merge_turn_evidence(
    payloads: Sequence[Mapping[str, Any]],
) -> tuple[EvidencePack, int]:
    """Merge this run's evidence packs and report ID collisions.

    The collision count is surfaced rather than folded away: an ambiguous ID
    means validation cannot know which record a citation refers to.
    """
    return merge_evidence_payloads(payloads)


class RagExecutionRequest(BaseModel):
    """One RAG invocation's objective and authenticated scope."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    objective: str
    conversation_id: str | None = None
    user_id: str | None = None
    device_id: str | None = None
    model_request: dict[str, Any] | None = None
    history: list[Any] = Field(default_factory=list)
    persona: str | None = None
    attachments: list[Any] = Field(default_factory=list)
    allowed_tool_ids: tuple[str, ...] = ()
    mode: RagMode = "public"
    task_id: str | None = None
    thread_id: str | None = None
    turn_id: str | None = None
    dispatch_id: str | None = None


class RagGroundingReport(BaseModel):
    """What validation actually decided, and on what basis."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    validated: bool
    outcome: GroundingOutcome
    regeneration_count: int = 0
    claim_count: int = 0
    cited_claim_count: int = 0
    evidence_id_count: int = 0
    ambiguous_evidence_id_count: int = 0
    reason_codes: tuple[str, ...] = ()

    def to_metadata(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class RagExecutionResult(BaseModel):
    """The grounded outcome of one RAG run."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    content: str
    abstained: bool
    grounding: RagGroundingReport
    evidence_ids: tuple[str, ...] = ()
    evidence: tuple[dict[str, Any], ...] = ()
    artifacts: tuple[dict[str, Any], ...] = ()
    images: tuple[dict[str, Any], ...] = ()
    mode: RagMode = "public"
    task_id: str | None = None


def _append_records(existing: Any, update: Any) -> list[dict[str, Any]]:
    """Append only server-produced private records.

    The graph may revisit its model node several times.  These reducers keep
    artifacts and evidence from every tool round without putting request scope
    into the compiled graph object.
    """
    before = list(existing or ())
    additions = update if isinstance(update, (list, tuple)) else [update]
    before.extend(item for item in additions if isinstance(item, Mapping))
    return [dict(item) for item in before]


class RagExecutionState(TypedDict):
    """Namespaced private RAG channels embedded in ``WorkflowState``.

    A compiled RAG graph is always a child of the production workflow.  Prefixing
    every channel prevents the child from treating the parent conversation's
    public ``messages`` channel as its ReAct transcript.
    """

    rag_request: dict[str, Any]
    rag_runtime_context: NotRequired[dict[str, Any]]
    rag_messages: Annotated[list[BaseMessage], add_messages]
    rag_evidence_payloads: NotRequired[Annotated[list[dict[str, Any]], _append_records]]
    rag_artifacts: NotRequired[Annotated[list[dict[str, Any]], _append_records]]
    rag_images: NotRequired[Annotated[list[dict[str, Any]], _append_records]]
    rag_evidence: NotRequired[EvidencePack | None]
    rag_ambiguous_evidence_id_count: NotRequired[int]
    rag_answer: NotRequired[GroundedAnswer | None]
    rag_regeneration_count: NotRequired[int]
    rag_finalization: NotRequired[Any]
    rag_needs_regeneration: NotRequired[bool]
    rag_retrieved: NotRequired[bool]
    rag_tool_rounds: NotRequired[int]
    rag_result: NotRequired[RagExecutionResult | None]


class RagWorkerExecutionState(RagExecutionState):
    """Private wrapper state for one parallel Planning RAG worker."""

    planning_worker_task: Any
    conversation_id: NotRequired[str | None]
    user_id: NotRequired[str | None]
    device_id: NotRequired[str | None]
    persona: NotRequired[str | None]
    attachments: NotRequired[list[Any] | None]
    context: NotRequired[dict[str, Any] | None]
    turn_identity: NotRequired[Any]


class RagWorkerExecutionOutput(TypedDict):
    """The only worker-wrapper value allowed back into the outer graph."""

    worker_results: list[WorkerResult]


class RagExecutionGraph:
    """One reusable RAG topology with per-invocation authenticated state.

    Compiled topology is safe to share; caller identity, attachments, tool
    allowance, messages, and server records live only in ``RagExecutionState``
    for one invocation.  This is deliberately a graph object rather than a
    factory of per-worker graphs so public RAG and Planning workers cannot
    silently drift apart.
    """

    def __init__(
        self,
        *,
        runtime: Any,
        grounded_answer_gate: GroundedAnswerGate,
        settings: Any,
        checkpointer: Any | None = None,
    ) -> None:
        self._runtime = runtime
        self._gate = grounded_answer_gate
        self._settings = settings
        self._checkpointer = checkpointer
        self.compile_count = 0

        graph = StateGraph(RagExecutionState)

        graph.add_node("rag_model", self._model_node)
        graph.add_node("rag_tools", self._tools_node)
        graph.add_node("collect_rag_outputs", self._collect_outputs)
        graph.add_node("validate_grounding", self._validate)
        graph.add_node("regenerate_grounded", self._regenerate)
        graph.add_node("package_rag_result", self._package)
        graph.add_edge(START, "rag_model")
        graph.add_conditional_edges(
            "rag_model", self._after_model, {"tools": "rag_tools", "validate": "validate_grounding"}
        )
        graph.add_edge("rag_tools", "collect_rag_outputs")
        graph.add_edge("collect_rag_outputs", "rag_model")
        graph.add_conditional_edges(
            "validate_grounding",
            self._after_validation,
            {"result": "package_rag_result", "regenerate": "regenerate_grounded"},
        )
        graph.add_edge("regenerate_grounded", "validate_grounding")
        graph.add_edge("package_rag_result", END)

        # This graph is deliberately compiled as a checkpointed *child*.  A
        # root workflow owns the real saver and LangGraph inherits it for this
        # subgraph; no production caller may invoke this compiled graph alone.
        self._compiled = graph.compile(checkpointer=True)
        self._worker_compiled = self._build_worker_subgraph()
        self.compile_count += 1

    @property
    def compiled(self) -> Any:
        """The one child graph embedded by the production workflow."""
        return self._compiled

    @property
    def worker_subgraph(self) -> Any:
        """Nested wrapper whose only parent output is one ``WorkerResult``."""
        return self._worker_compiled

    def _build_worker_subgraph(self) -> Any:
        graph = StateGraph(RagWorkerExecutionState, output_schema=RagWorkerExecutionOutput)
        graph.add_node("prepare_worker_rag", self._prepare_worker)
        graph.add_node("rag_execution", self._compiled)
        graph.add_node("package_worker_rag", self._package_worker)
        graph.add_edge(START, "prepare_worker_rag")
        graph.add_edge("prepare_worker_rag", "rag_execution")
        graph.add_edge("rag_execution", "package_worker_rag")
        graph.add_edge("package_worker_rag", END)
        return graph.compile(checkpointer=True)

    @staticmethod
    async def _prepare_worker(state: RagWorkerExecutionState) -> dict[str, Any]:
        task = state.get("planning_worker_task")
        if task is None:
            raise RuntimeError("RAG worker wrapper reached without a canonical task")
        turn_identity = state.get("turn_identity")
        return {
            "rag_request": RagExecutionRequest(
                objective=str(getattr(task, "objective", "")),
                conversation_id=state.get("conversation_id"),
                user_id=state.get("user_id"),
                device_id=state.get("device_id"),
                model_request=getattr(task, "model_request", None),
                persona=state.get("persona"),
                attachments=list(state.get("attachments") or []),
                allowed_tool_ids=tuple(getattr(task, "allowed_tool_ids", ()) or ()),
                mode="worker",
                task_id=str(getattr(task, "task_id", "")),
                thread_id=str(getattr(turn_identity, "checkpoint_thread_id", "") or "") or None,
                turn_id=str(getattr(turn_identity, "turn_id", "") or "") or None,
                dispatch_id=str(getattr(task, "dispatch_id", "") or "") or None,
            ).model_dump(mode="python"),
            "rag_messages": [HumanMessage(content=str(getattr(task, "objective", "")))],
            "rag_runtime_context": {"context": dict(state.get("context") or {})},
            "rag_regeneration_count": 0,
            "rag_retrieved": False,
            "rag_tool_rounds": 0,
        }

    @staticmethod
    async def _package_worker(state: RagWorkerExecutionState) -> dict[str, Any]:
        task = state.get("planning_worker_task")
        result = state.get("rag_result")
        if task is None or not isinstance(result, RagExecutionResult):
            raise RuntimeError("RAG worker wrapper completed without task/result")
        return {
            "worker_results": [
                WorkerResult(
                    dispatch_id=str(getattr(task, "dispatch_id", "")),
                    task_id=str(getattr(task, "task_id", "")),
                    position=int(getattr(task, "position", 0)),
                    agent_id=str(getattr(task, "agent_id", "rag_agent")),
                    status="completed",
                    content=result.content,
                    evidence=tuple(result.evidence),
                    artifacts=tuple(result.artifacts),
                    images=tuple(result.images),
                )
            ]
        }

    # -- nodes -----------------------------------------------------------

    async def _model_node(self, state: RagExecutionState) -> dict[str, Any]:
        """Run one model step after making the current server evidence visible."""
        request = _request_from_state(state)
        update: dict[str, Any] = {
            "rag_regeneration_count": int(state.get("rag_regeneration_count") or 0)
        }
        if not state.get("rag_retrieved") and callable(getattr(self._runtime, "retrieve", None)):
            payload = await self._runtime.retrieve(request)
            update.update(_records_from_payload(payload))
            update["rag_retrieved"] = True

        evidence, ambiguous = self._evidence_for(state, update)
        update["rag_ambiguous_evidence_id_count"] = ambiguous

        model = getattr(self._runtime, "model", None)
        if callable(model):
            produced = await _call_model(
                model, request, state.get("rag_messages") or [], evidence, state=state
            )
        else:
            answer = await self._runtime.answer(request, evidence)
            produced = answer

        answer, message = _model_output(produced)
        if answer is not None:
            update["rag_answer"] = answer
        if message is not None:
            update["rag_messages"] = [message]
        return update

    async def _tools_node(self, state: RagExecutionState) -> dict[str, Any]:
        """Execute only authenticated tool calls and retain their server records."""
        request = _request_from_state(state)
        calls = _last_tool_calls(state.get("rag_messages") or [])
        authorizer = getattr(self._runtime, "authorize_tool_calls", None)
        executor = getattr(self._runtime, "execute_authorized_tools", None)
        if not callable(authorizer) or not callable(executor):
            raise RuntimeError(
                "RAG runtime must provide authenticated authorization and execution hooks"
            )
        allowed, refused, tool_map = await authorizer(request, calls)

        approved, approval_rejections = self._approve_calls(
            request=request, calls=allowed, tool_map=tool_map, state=state
        )
        update: dict[str, Any] = {}
        refused = [*refused, *approval_rejections]
        messages = [_refused_tool_message(call) for call in refused]
        if refused:
            update["rag_artifacts"] = [_refused_tool_artifact(call) for call in refused]

        if approved:
            outputs, artifacts, images = await _call_tool_executor(
                executor, request, approved, state
            )
            messages.extend(_tool_message(output) for output in outputs)
            update["rag_artifacts"] = [*update.get("rag_artifacts", []), *artifacts]
            update["rag_images"] = images
            payloads = _evidence_payloads_from_records([*outputs, *artifacts])
            if payloads:
                update["rag_evidence_payloads"] = payloads

        if messages:
            update["rag_messages"] = messages
        update["rag_tool_rounds"] = int(state.get("rag_tool_rounds") or 0) + 1
        return update

    @staticmethod
    def _approve_calls(
        *,
        request: RagExecutionRequest,
        calls: list[dict[str, Any]],
        tool_map: dict[str, Any],
        state: RagExecutionState,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Use the production HITL payload/decision pipeline before execution."""
        if not calls:
            return [], []
        from app.ai.hitl_config import (
            build_tool_interrupt_payload,
            calls_requiring_approval,
            policy_from_context,
        )
        from app.ai.utils import apply_hitl_decisions

        context = (state.get("rag_runtime_context") or {}).get("context")
        policy = policy_from_context(context if isinstance(context, dict) else None)
        gated_ids = calls_requiring_approval(calls, policy=policy, tool_map=tool_map)
        if not gated_ids:
            return calls, []
        gated = [call for call in calls if str(call.get("id") or "") in gated_ids]
        decisions = interrupt(
            build_tool_interrupt_payload(gated, tool_map=tool_map, device_id=request.device_id)
        )
        approved_gated, rejected = apply_hitl_decisions(gated, decisions or [])
        approved_by_id = {str(call.get("id") or ""): call for call in approved_gated}
        approved = [
            approved_by_id.get(str(call.get("id") or ""), call)
            for call in calls
            if str(call.get("id") or "") not in gated_ids
            or str(call.get("id") or "") in approved_by_id
        ]
        rejected_calls = [
            call for call in gated if str(call.get("id") or "") in rejected
        ]
        return approved, rejected_calls

    async def _collect_outputs(self, state: RagExecutionState) -> dict[str, Any]:
        """Merge only records the server, not the model, produced."""
        _evidence, ambiguous = self._evidence_for(state)
        # ``EvidencePack`` contains immutable dataclasses and mapping proxies,
        # which are deliberately not checkpoint values.  Its server-produced
        # input payloads are persisted; every node reconstructs the pack.
        return {"rag_ambiguous_evidence_id_count": ambiguous}

    async def _validate(self, state: RagExecutionState) -> dict[str, Any]:
        """Validate every terminal draft and reserve exactly one regeneration."""
        request = _request_from_state(state)
        evidence, _ambiguous = self._evidence_for(state)
        answer = state.get("rag_answer") or _answer_from_messages(state.get("rag_messages") or [])
        answer = answer or GroundedAnswer()
        ambiguous = int(state.get("rag_ambiguous_evidence_id_count") or 0)
        regeneration_count = int(state.get("rag_regeneration_count") or 0)

        validation = self._gate.validate(answer, evidence)
        if answer.abstained:
            return {
                "rag_answer": answer,
                "rag_needs_regeneration": False,
                "rag_finalization": _finalization(
                    answer, validation, regeneration_count > 0, ambiguous, "abstained"
                ),
            }
        if validation.valid:
            return {
                "rag_answer": answer,
                "rag_needs_regeneration": False,
                "rag_finalization": _finalization(
                    answer,
                    validation,
                    regeneration_count > 0,
                    ambiguous,
                    "regenerated" if regeneration_count else "accepted",
                ),
            }
        if regeneration_count < 1:
            return {
                "rag_answer": answer,
                "rag_needs_regeneration": True,
                "rag_finalization": _finalization(
                    answer, validation, False, ambiguous, "regenerating"
                ),
            }

        abstained = self._gate.abstain(
            question=request.objective, evidence=evidence, reason_codes=validation.reason_codes
        )
        return {
            "rag_answer": abstained,
            "rag_needs_regeneration": False,
            "rag_finalization": _finalization(abstained, validation, True, ambiguous, "abstained"),
        }

    async def _regenerate(self, state: RagExecutionState) -> dict[str, Any]:
        request = _request_from_state(state)
        evidence, _ambiguous = self._evidence_for(state)
        finalization = state.get("rag_finalization")
        reason_codes = tuple((finalization or {}).get("reason_codes") or ())
        regenerate = getattr(self._runtime, "regenerate", None)
        answer = None
        if callable(regenerate):
            answer = await _call_regenerator(
                regenerate, request=request, evidence=evidence, reason_codes=reason_codes
            )
        if not isinstance(answer, GroundedAnswer):
            answer = self._gate.abstain(
                question=request.objective, evidence=evidence, reason_codes=reason_codes
            )
        return {"rag_answer": answer, "rag_regeneration_count": 1, "rag_needs_regeneration": False}

    async def _package(self, state: RagExecutionState) -> dict[str, Any]:
        request = _request_from_state(state)
        evidence, _ambiguous = self._evidence_for(state)
        finalization = state.get("rag_finalization")
        answer = state.get("rag_answer") or GroundedAnswer()

        outcome = _outcome_for(finalization, answer, evidence)
        content = _render(answer, evidence)
        report = RagGroundingReport(
            validated=True,
            outcome=outcome,
            regeneration_count=int(state.get("rag_regeneration_count") or 0),
            claim_count=int((finalization or {}).get("claim_count", len(answer.claims))),
            cited_claim_count=int(
                (finalization or {}).get(
                    "cited_claim_count", sum(bool(claim.evidence_ids) for claim in answer.claims)
                )
            ),
            evidence_id_count=len(evidence.evidence_ids),
            ambiguous_evidence_id_count=int(state.get("rag_ambiguous_evidence_id_count") or 0),
            reason_codes=tuple(
                (finalization or {}).get("reason_codes") or ()
            ),
        )
        result = RagExecutionResult(
            content=content,
            abstained=bool(answer.abstained),
            grounding=report,
            evidence_ids=tuple(evidence.evidence_ids),
            evidence=tuple(evidence.to_dict().get("records", ())),
            artifacts=tuple(_dict_records(state.get("rag_artifacts"))),
            images=tuple(_dict_records(state.get("rag_images"))),
            mode=request.mode,
            task_id=request.task_id,
        )
        return {"rag_result": result}

    # -- helpers ---------------------------------------------------------

    def _evidence_for(
        self, state: RagExecutionState, update: Mapping[str, Any] | None = None
    ) -> tuple[EvidencePack, int]:
        payloads = [*_dict_records(state.get("rag_evidence_payloads"))]
        payloads.extend(_dict_records((update or {}).get("rag_evidence_payloads")))
        payloads.extend(_evidence_payloads_from_records(_dict_records(state.get("rag_artifacts"))))
        payloads.extend(
            _evidence_payloads_from_records(_dict_records((update or {}).get("rag_artifacts")))
        )
        return merge_turn_evidence(payloads)

    def _after_model(self, state: RagExecutionState) -> Literal["tools", "validate"]:
        has_calls = bool(_last_tool_calls(state.get("rag_messages") or []))
        max_rounds = int(getattr(self._settings, "agentic_max_iterations", 4) or 4)
        if has_calls and int(state.get("rag_tool_rounds") or 0) < max_rounds:
            return "tools"
        return "validate"

    @staticmethod
    def _after_validation(state: RagExecutionState) -> Literal["result", "regenerate"]:
        return "regenerate" if state.get("rag_needs_regeneration") else "result"

class RagAgentExecutionRuntime:
    """Adapt the current RAG capability object to the shared graph contract.

    The adapter owns no request state.  It makes the existing model and
    constrained-regeneration capabilities available to the graph while the
    graph owns messages, validation, and result provenance.
    """

    def __init__(self, rag_agent: Any) -> None:
        self._rag_agent = rag_agent

    @property
    def tools(self) -> list[Any]:
        return list(getattr(self._rag_agent, "tools", ()) or ())

    async def model(
        self,
        request: RagExecutionRequest,
        messages: list[BaseMessage],
        evidence: EvidencePack,
        state: RagExecutionState | None = None,
    ) -> Any:
        """Run one RAG model turn with the graph's private tool transcript.

        ``RAGAgent.process_message`` is the model adapter (prompt, selected
        model, and tool binding); this graph remains the only owner of the
        ReAct loop.  In particular, each model turn sees the exact AI/Tool
        messages that this graph produced, rather than a second hidden loop.
        """
        from app.ai.schemas import AgentMessage, MessageRole

        initialize = getattr(self._rag_agent, "_init_tools", None)
        if callable(initialize):
            await initialize()
        max_rounds = int(
            getattr(getattr(self._rag_agent, "settings", None), "agentic_max_iterations", 4) or 4
        )
        force_final = int((state or {}).get("rag_tool_rounds") or 0) >= max_rounds
        return await self._rag_agent.process_message(
            AgentMessage(
                role=MessageRole.USER,
                content=request.objective,
                metadata={
                    "original_query": request.objective,
                    "history": request.history,
                    "persona": request.persona,
                    "model_request": request.model_request,
                    "user_id": request.user_id,
                    "device_id": request.device_id,
                    "rag_tool_messages": [
                        message
                        for message in messages
                        if isinstance(message, (AIMessage, ToolMessage))
                    ],
                    "agentic_images": _dict_records((state or {}).get("rag_images")),
                    "rag_force_final_response": force_final,
                    "rag_tool_budget_notice": (
                        "The RAG tool budget is exhausted. Produce the final answer from the "
                        "retrieved evidence and do not call tools."
                        if force_final
                        else None
                    ),
                    "rag_execution_evidence": [_as_record(record) for record in evidence.records],
                },
                attachments=list(request.attachments),
            ),
            request.conversation_id,
        )

    async def answer(self, request: RagExecutionRequest, evidence: EvidencePack) -> Any:
        """Compatibility adapter for runtimes that call the old hook directly."""
        return await self.model(request, [], evidence)

    async def _live_tool_map(self, request: RagExecutionRequest) -> dict[str, Any]:
        """Resolve the actual tool objects for this authenticated invocation."""
        from app.ai.tool_execution import ensure_agent_tool_map

        initialize = getattr(self._rag_agent, "_init_tools", None)
        if callable(initialize):
            await initialize()
        tool_map = await ensure_agent_tool_map(
            self._rag_agent,
            conversation_id=request.conversation_id,
            user_id=request.user_id,
            device_id=request.device_id,
        )
        # Search is a server-owned RAG action, but it still has one canonical
        # identity that scope/approval policy can evaluate.
        tool_map.setdefault(
            "search_documents",
            SimpleNamespace(
                name="search_documents",
                metadata={
                    "qualified_tool_id": "internal::search_documents",
                    "tool_origin": "internal",
                },
            ),
        )
        return tool_map

    async def authorize_tool_calls(
        self, request: RagExecutionRequest, calls: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        """Authorize each call against a live, qualified identity, fail closed.

        Public RAG may omit a scope allowlist, but it may never omit a resolved
        server-owned identity.  Workers additionally require every identity to
        be inside their validated task scope.
        """
        tool_map = await self._live_tool_map(request)
        allowed_ids = set(request.allowed_tool_ids)
        allowed: list[dict[str, Any]] = []
        refused: list[dict[str, Any]] = []
        for call in calls:
            name = str(call.get("name") or "")
            identity = _qualified_tool_id(tool_map.get(name), name)
            is_scoped_worker = request.mode == "worker"
            if not identity or (is_scoped_worker and identity not in allowed_ids):
                refused.append(call)
                continue
            if allowed_ids and identity not in allowed_ids:
                refused.append(call)
                continue
            allowed.append(call)
        return allowed, refused, tool_map

    async def execute_authorized_tools(
        self,
        request: RagExecutionRequest,
        tool_calls: list[dict[str, Any]],
        state: RagExecutionState,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """Re-resolve identity immediately before the side-effecting call.

        The second live lookup closes the time-of-check/time-of-use window
        between approval and execution. A changed or vanished tool receives no
        execution attempt.
        """
        allowed, _refused, tool_map = await self.authorize_tool_calls(request, tool_calls)
        if len(allowed) != len(tool_calls):
            return (
                [
                    {
                        "tool_call_id": str(call.get("id") or ""),
                        "name": str(call.get("name") or "tool"),
                        "content": "Error: tool identity changed before execution.",
                        "status": "error",
                    }
                    for call in tool_calls
                    if call not in allowed
                ],
                [
                    {
                        "tool_call_id": str(call.get("id") or ""),
                        "tool": str(call.get("name") or "tool"),
                        "status": "error",
                        "error_code": "tool_identity_changed",
                    }
                    for call in tool_calls
                    if call not in allowed
                ],
                [],
            )
        return await self.execute_tools(request, allowed, state, resolved_tool_map=tool_map)

    async def execute_tools(
        self,
        request: RagExecutionRequest,
        tool_calls: list[dict[str, Any]],
        state: RagExecutionState,
        *,
        resolved_tool_map: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """Execute this graph turn's authenticated RAG tools.

        The RAG agent discovers tools lazily, so a graph constructed before
        workflow initialization must resolve the live map at execution time.
        ``search_documents`` has server-owned evidence packaging; every other
        tool goes through the standard scoped executor.
        """
        from app.ai.rag_tool_actions import (
            canonicalize_rag_tool_call,
            execute_rag_search_tool_call,
        )
        from app.ai.token_counter import TokenCounter
        from app.ai.tool_context import rich_response_capable_from_context, tool_execution_context
        from app.ai.tool_execution import ensure_agent_tool_map, execute_tool_calls
        from app.ai.utils import normalize_tool_call

        initialize = getattr(self._rag_agent, "_init_tools", None)
        if callable(initialize):
            await initialize()

        runtime_context = dict(state.get("rag_runtime_context") or {})
        context = dict(runtime_context.get("context") or {})
        before_images = {
            str(image.get("id") or image.get("image_id") or "")
            for image in context.get("agentic_images") or []
            if isinstance(image, Mapping)
        }
        normalized = [
            canonicalize_rag_tool_call(normalize_tool_call(call)) for call in tool_calls
        ]
        outputs: list[dict[str, Any]] = []
        artifacts: list[dict[str, Any]] = []
        images: list[dict[str, Any]] = []

        search_calls = [call for call in normalized if call.get("name") == "search_documents"]
        other_calls = [call for call in normalized if call.get("name") != "search_documents"]
        if other_calls:
            tool_map = resolved_tool_map or await ensure_agent_tool_map(
                self._rag_agent,
                conversation_id=request.conversation_id,
                user_id=request.user_id,
                device_id=request.device_id,
            )
            with tool_execution_context(
                request.conversation_id,
                request.user_id,
                getattr(self._rag_agent, "tool_state_key", None)
                or getattr(self._rag_agent, "agent_config_key", None)
                or "rag",
                request.device_id,
                rich_response_capable=rich_response_capable_from_context(
                    runtime_context.get("context")
                ),
                thread_id=request.thread_id,
                turn_id=request.turn_id,
                dispatch_id=request.dispatch_id or "top-level",
                task_id=request.task_id or "rag_agent",
            ):
                executed, produced_artifacts, produced_images = await execute_tool_calls(
                    tool_calls=other_calls,
                    tool_map=tool_map,
                    capture_images=True,
                    device_id=request.device_id,
                    agent=self._rag_agent,
                    conversation_id=request.conversation_id,
                    user_id=request.user_id,
                )
            outputs.extend(_dict_records(executed))
            artifacts.extend(_dict_records(produced_artifacts))
            images.extend(_dict_records(produced_images))

        for call in search_calls:
            search = await execute_rag_search_tool_call(
                rag_agent=self._rag_agent,
                tool_call=call,
                conversation_id=request.conversation_id,
                user_id=request.user_id,
                context=context,
                question=request.objective,
                max_agentic_images=int(
                    getattr(getattr(self._rag_agent, "settings", None), "agentic_rag_max_images", 6)
                ),
                allowance=None,
                remaining_allowance=0,
                evidence_token_counter=TokenCounter(),
                evidence_provider=str((request.model_request or {}).get("provider") or "gemini"),
                evidence_model=str(
                    (request.model_request or {}).get("model") or "gemini-2.5-flash"
                ),
            )
            outputs.append(
                {
                    "tool_call_id": str(call.get("id") or ""),
                    "name": str(call.get("name") or "search_documents"),
                    "content": search.public_text,
                }
            )
            artifacts.append(dict(search.artifact))

        for image in context.get("agentic_images") or []:
            if not isinstance(image, Mapping):
                continue
            image_id = str(image.get("id") or image.get("image_id") or "")
            if image_id and image_id in before_images:
                continue
            images.append(dict(image))
        return outputs, artifacts, images

    async def regenerate(
        self,
        *,
        question: str,
        evidence: EvidencePack,
        reason_codes: tuple[str, ...],
        conversation_id: str | None = None,
        user_id: str | None = None,
        model_request: dict[str, Any] | None = None,
    ) -> GroundedAnswer | None:
        regenerate = getattr(self._rag_agent, "regenerate_grounded_answer", None)
        if not callable(regenerate):
            return None
        return await regenerate(
            question=question,
            evidence=evidence,
            reason_codes=reason_codes,
            conversation_id=conversation_id,
            user_id=user_id,
            model_request=model_request,
        )


def _dict_records(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, (list, tuple)):
        return []
    return [dict(item) for item in value if isinstance(item, Mapping)]


def _request_from_state(state: RagExecutionState) -> RagExecutionRequest:
    """Rehydrate the request value after checkpoint-safe dict persistence."""
    value = state.get("rag_request")
    if isinstance(value, RagExecutionRequest):  # keeps direct unit harnesses ergonomic
        return value
    return RagExecutionRequest.model_validate(value or {})


def _as_record(record: Any) -> dict[str, Any]:
    if isinstance(record, Mapping):
        return dict(record)
    dump = getattr(record, "model_dump", None)
    if callable(dump):
        dumped = dump(mode="json")
        return dict(dumped) if isinstance(dumped, Mapping) else {}
    values = getattr(record, "__dict__", None)
    return dict(values) if isinstance(values, Mapping) else {}


def _qualified_tool_id(tool: Any, exposed_name: str) -> str:
    """Resolve a canonical tool id and fail closed on malformed metadata."""
    if tool is None:
        return ""
    try:
        from app.ai.tool_execution_policy import resolve_tool_identity

        return str(resolve_tool_identity(tool, exposed_tool_name=exposed_name).qualified_tool_id)
    except Exception:  # noqa: BLE001 - unauthenticated tools are never allowed
        return ""


def _records_from_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        return {}
    update: dict[str, Any] = {"rag_evidence_payloads": [dict(payload)]}
    artifacts = _dict_records(payload.get("artifacts"))
    images = _dict_records(payload.get("images"))
    if artifacts:
        update["rag_artifacts"] = artifacts
    if images:
        update["rag_images"] = images
    return update


def _evidence_payloads_from_records(records: Sequence[Any]) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, Mapping):
            continue
        evidence = record.get("rag_evidence") or record.get("evidence")
        if isinstance(evidence, Mapping):
            payloads.append(dict(evidence))
        elif isinstance(record.get("records"), list):
            payloads.append(dict(record))
    return payloads


async def _call_model(
    model: Any,
    request: RagExecutionRequest,
    messages: list[BaseMessage],
    evidence: EvidencePack,
    *,
    state: RagExecutionState,
) -> Any:
    try:
        return await model(request=request, messages=messages, evidence=evidence, state=state)
    except TypeError:
        try:
            return await model(request=request, messages=messages, evidence=evidence)
        except TypeError:
            try:
                return await model(request, messages, evidence)
            except TypeError:
                return await model(request, evidence)


def _model_output(produced: Any) -> tuple[GroundedAnswer | None, AIMessage | None]:
    if isinstance(produced, GroundedAnswer):
        return produced, AIMessage(content=produced.raw_text or "")
    if isinstance(produced, AIMessage):
        return parse_grounded_answer(str(produced.content or "")), produced
    message = getattr(getattr(produced, "message", None), "content", None)
    tool_calls = getattr(getattr(produced, "message", None), "tool_calls", None)
    if message is not None or tool_calls:
        ai_message = AIMessage(content=str(message or ""), tool_calls=tool_calls or [])
        return parse_grounded_answer(str(message or "")), ai_message
    if isinstance(produced, Mapping):
        content = str(produced.get("content") or "")
        tool_calls = produced.get("tool_calls") or []
        return parse_grounded_answer(content), AIMessage(content=content, tool_calls=tool_calls)
    if isinstance(produced, str):
        return parse_grounded_answer(produced), AIMessage(content=produced)
    return None, None


def _last_ai_message(messages: Sequence[BaseMessage]) -> AIMessage | None:
    return next((message for message in reversed(messages) if isinstance(message, AIMessage)), None)


def _last_tool_calls(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    message = _last_ai_message(messages)
    if message is None or not message.tool_calls:
        return []
    return [dict(call) for call in message.tool_calls if isinstance(call, Mapping)]


def _answer_from_messages(messages: Sequence[BaseMessage]) -> GroundedAnswer | None:
    message = _last_ai_message(messages)
    return parse_grounded_answer(str(message.content or "")) if message is not None else None


async def _call_tool_executor(
    executor: Any,
    request: RagExecutionRequest,
    calls: list[dict[str, Any]],
    state: RagExecutionState,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    try:
        produced = await executor(request=request, tool_calls=calls, state=state)
    except TypeError:
        produced = await executor(request, calls, state)
    if isinstance(produced, tuple) and len(produced) == 3:
        outputs, artifacts, images = produced
    elif isinstance(produced, Mapping):
        outputs = produced.get("outputs") or produced.get("tool_outputs") or []
        artifacts = produced.get("artifacts") or []
        images = produced.get("images") or []
    else:
        outputs, artifacts, images = produced or [], [], []
    return _dict_records(outputs), _dict_records(artifacts), _dict_records(images)


async def _call_regenerator(
    regenerate: Any,
    *,
    request: RagExecutionRequest,
    evidence: EvidencePack,
    reason_codes: tuple[str, ...],
) -> Any:
    try:
        return await regenerate(
            question=request.objective,
            evidence=evidence,
            reason_codes=reason_codes,
            conversation_id=request.conversation_id,
            user_id=request.user_id,
            model_request=request.model_request,
        )
    except TypeError:
        return await regenerate(reason_codes=reason_codes)


def _tool_message(output: Mapping[str, Any]) -> ToolMessage:
    return ToolMessage(
        content=str(output.get("content") or ""),
        tool_call_id=str(output.get("tool_call_id") or ""),
        name=str(output.get("name") or "tool"),
        status="error" if output.get("status") == "error" else "success",
    )


def _refused_tool_message(call: Mapping[str, Any]) -> ToolMessage:
    return ToolMessage(
        content="Error: this tool is outside the authenticated worker scope.",
        tool_call_id=str(call.get("id") or ""),
        name=str(call.get("name") or "tool"),
        status="error",
    )


def _unknown_tool_message(call: Mapping[str, Any]) -> ToolMessage:
    return ToolMessage(
        content=f"Error: Tool {str(call.get('name') or 'tool')} is unavailable.",
        tool_call_id=str(call.get("id") or ""),
        name=str(call.get("name") or "tool"),
        status="error",
    )


def _refused_tool_artifact(call: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "tool_call_id": str(call.get("id") or ""),
        "tool": str(call.get("name") or "tool"),
        "status": "error",
        "error_code": "tool_not_allowed",
    }


def _finalization(
    answer: GroundedAnswer,
    validation: Any,
    regenerated: bool,
    ambiguous_evidence_id_count: int,
    outcome: str,
) -> dict[str, Any]:
    """Return checkpoint-safe validation data, never live helper objects."""
    return {
        "reason_codes": list(getattr(validation, "reason_codes", ()) or ()),
        "regenerated": regenerated,
        "claim_count": len(answer.claims),
        "cited_claim_count": sum(bool(claim.evidence_ids) for claim in answer.claims),
        "ambiguous_evidence_id_count": ambiguous_evidence_id_count,
        "outcome": outcome,
    }


def _outcome_for(
    finalization: Any, answer: GroundedAnswer, evidence: EvidencePack
) -> GroundingOutcome:
    """Name what validation decided.

    ``clarification`` is a real outcome: with no evidence retrieved and nothing
    asserted, asking the user a bounded question is the correct grounded
    response. An invalid regenerated answer is never released; it is an
    explicit server-authored abstention.
    """
    if answer.abstained:
        return "abstained"
    if not answer.claims and not evidence.records and (answer.raw_text or "").strip():
        return "clarification"
    return "regenerated" if (finalization or {}).get("regenerated") else "accepted"


def _render(answer: GroundedAnswer, evidence: EvidencePack) -> str:
    if answer.abstained:
        return render_grounded_answer(answer, evidence, text=answer.raw_text)
    if not answer.claims:
        return str(answer.raw_text or "")
    return render_grounded_answer(answer, evidence, text=answer.raw_text)
