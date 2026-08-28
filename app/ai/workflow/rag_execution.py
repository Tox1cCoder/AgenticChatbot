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
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import NotRequired, TypedDict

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
    "RagExecutionGraphFactory",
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
    """Private state of one RAG run. Never shared across users or requests."""

    request: RagExecutionRequest
    runtime_context: NotRequired[dict[str, Any]]
    messages: Annotated[list[BaseMessage], add_messages]
    evidence_payloads: NotRequired[Annotated[list[dict[str, Any]], _append_records]]
    artifacts: NotRequired[Annotated[list[dict[str, Any]], _append_records]]
    images: NotRequired[Annotated[list[dict[str, Any]], _append_records]]
    evidence: NotRequired[EvidencePack | None]
    ambiguous_evidence_id_count: NotRequired[int]
    answer: NotRequired[GroundedAnswer | None]
    regeneration_count: NotRequired[int]
    finalization: NotRequired[Any]
    needs_regeneration: NotRequired[bool]
    retrieved: NotRequired[bool]
    tool_rounds: NotRequired[int]
    result: NotRequired[RagExecutionResult | None]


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
        self._tools = list(getattr(runtime, "tools", ()) or ())
        self._tool_node = (
            ToolNode(self._tools, handle_tool_errors=False)
            if self._tools and not callable(getattr(runtime, "execute_tools", None))
            else None
        )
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

        # A supplied saver (or ``True`` from a parent subgraph) is inherited.
        # Standalone invocations deliberately compile without one: LangGraph
        # rejects ``checkpointer=True`` for a root graph that has no parent.
        self._compiled = (
            graph.compile(checkpointer=self._checkpointer)
            if self._checkpointer is not None
            else graph.compile()
        )
        self.compile_count += 1

    # -- nodes -----------------------------------------------------------

    async def _model_node(self, state: RagExecutionState) -> dict[str, Any]:
        """Run one model step after making the current server evidence visible."""
        request = state["request"]
        update: dict[str, Any] = {"regeneration_count": int(state.get("regeneration_count") or 0)}
        if not state.get("retrieved") and callable(getattr(self._runtime, "retrieve", None)):
            payload = await self._runtime.retrieve(request)
            update.update(_records_from_payload(payload))
            update["retrieved"] = True

        evidence, ambiguous = self._evidence_for(state, update)
        update["evidence"] = evidence
        update["ambiguous_evidence_id_count"] = ambiguous

        model = getattr(self._runtime, "model", None)
        if callable(model):
            produced = await _call_model(
                model, request, state.get("messages") or [], evidence, state=state
            )
        else:
            answer = await self._runtime.answer(request, evidence)
            produced = answer

        answer, message = _model_output(produced)
        if answer is not None:
            update["answer"] = answer
        if message is not None:
            update["messages"] = [message]
        return update

    async def _tools_node(self, state: RagExecutionState) -> dict[str, Any]:
        """Execute only authenticated tool calls and retain their server records."""
        request = state["request"]
        calls = _last_tool_calls(state.get("messages") or [])
        allowed, refused = self._allowed_calls(request, calls)
        update: dict[str, Any] = {}
        messages = [_refused_tool_message(call) for call in refused]
        if refused:
            update["artifacts"] = [_refused_tool_artifact(call) for call in refused]

        executor = getattr(self._runtime, "execute_tools", None)
        if allowed and callable(executor):
            outputs, artifacts, images = await _call_tool_executor(
                executor, request, allowed, state
            )
            messages.extend(_tool_message(output) for output in outputs)
            update["artifacts"] = [*update.get("artifacts", []), *artifacts]
            update["images"] = images
            payloads = _evidence_payloads_from_records([*outputs, *artifacts])
            if payloads:
                update["evidence_payloads"] = payloads
        elif allowed and self._tool_node is not None:
            last = _last_ai_message(state.get("messages") or [])
            if last is not None:
                tool_state = await self._tool_node.ainvoke(
                    {"messages": [last.model_copy(update={"tool_calls": allowed})]}
                )
                messages.extend(
                    item
                    for item in tool_state.get("messages", [])
                    if isinstance(item, ToolMessage)
                )
        elif allowed:
            messages.extend(_unknown_tool_message(call) for call in allowed)

        if messages:
            update["messages"] = messages
        update["tool_rounds"] = int(state.get("tool_rounds") or 0) + 1
        return update

    async def _collect_outputs(self, state: RagExecutionState) -> dict[str, Any]:
        """Merge only records the server, not the model, produced."""
        evidence, ambiguous = self._evidence_for(state)
        return {"evidence": evidence, "ambiguous_evidence_id_count": ambiguous}

    async def _validate(self, state: RagExecutionState) -> dict[str, Any]:
        """Validate every terminal draft and reserve exactly one regeneration."""
        request = state["request"]
        evidence = state.get("evidence") or EvidencePack()
        answer = state.get("answer") or _answer_from_messages(state.get("messages") or [])
        answer = answer or GroundedAnswer()
        ambiguous = int(state.get("ambiguous_evidence_id_count") or 0)
        regeneration_count = int(state.get("regeneration_count") or 0)

        validation = self._gate.validate(answer, evidence)
        if answer.abstained:
            return {
                "answer": answer,
                "needs_regeneration": False,
                "finalization": _finalization(
                    answer, validation, regeneration_count > 0, ambiguous, "abstained"
                ),
            }
        if validation.valid:
            return {
                "answer": answer,
                "needs_regeneration": False,
                "finalization": _finalization(
                    answer,
                    validation,
                    regeneration_count > 0,
                    ambiguous,
                    "regenerated" if regeneration_count else "accepted",
                ),
            }
        if regeneration_count < 1:
            return {
                "answer": answer,
                "needs_regeneration": True,
                "finalization": _finalization(answer, validation, False, ambiguous, "regenerating"),
            }

        abstained = self._gate.abstain(
            question=request.objective, evidence=evidence, reason_codes=validation.reason_codes
        )
        return {
            "answer": abstained,
            "needs_regeneration": False,
            "finalization": _finalization(abstained, validation, True, ambiguous, "abstained"),
        }

    async def _regenerate(self, state: RagExecutionState) -> dict[str, Any]:
        request = state["request"]
        evidence = state.get("evidence") or EvidencePack()
        finalization = state.get("finalization")
        reason_codes = tuple(getattr(getattr(finalization, "validation", None), "reason_codes", ()))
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
        return {"answer": answer, "regeneration_count": 1, "needs_regeneration": False}

    async def _package(self, state: RagExecutionState) -> dict[str, Any]:
        request = state["request"]
        evidence = state.get("evidence") or EvidencePack()
        finalization = state.get("finalization")
        answer = state.get("answer") or GroundedAnswer()

        outcome = _outcome_for(finalization, answer, evidence)
        content = _render(answer, evidence)
        report = RagGroundingReport(
            validated=True,
            outcome=outcome,
            regeneration_count=int(state.get("regeneration_count") or 0),
            claim_count=getattr(finalization, "claim_count", len(answer.claims)),
            cited_claim_count=getattr(
                finalization,
                "cited_claim_count",
                sum(bool(claim.evidence_ids) for claim in answer.claims),
            ),
            evidence_id_count=len(evidence.evidence_ids),
            ambiguous_evidence_id_count=int(state.get("ambiguous_evidence_id_count") or 0),
            reason_codes=tuple(
                getattr(getattr(finalization, "validation", None), "reason_codes", ())
            ),
        )
        result = RagExecutionResult(
            content=content,
            abstained=bool(answer.abstained),
            grounding=report,
            evidence_ids=tuple(evidence.evidence_ids),
            evidence=tuple(evidence.to_dict().get("records", ())),
            artifacts=tuple(_dict_records(state.get("artifacts"))),
            images=tuple(_dict_records(state.get("images"))),
            mode=request.mode,
            task_id=request.task_id,
        )
        return {"result": result}

    # -- helpers ---------------------------------------------------------

    def _evidence_for(
        self, state: RagExecutionState, update: Mapping[str, Any] | None = None
    ) -> tuple[EvidencePack, int]:
        payloads = [*_dict_records(state.get("evidence_payloads"))]
        payloads.extend(_dict_records((update or {}).get("evidence_payloads")))
        payloads.extend(_evidence_payloads_from_records(_dict_records(state.get("artifacts"))))
        payloads.extend(
            _evidence_payloads_from_records(_dict_records((update or {}).get("artifacts")))
        )
        return merge_turn_evidence(payloads)

    def _after_model(self, state: RagExecutionState) -> Literal["tools", "validate"]:
        has_calls = bool(_last_tool_calls(state.get("messages") or []))
        max_rounds = int(getattr(self._settings, "agentic_max_iterations", 4) or 4)
        if has_calls and int(state.get("tool_rounds") or 0) < max_rounds:
            return "tools"
        return "validate"

    @staticmethod
    def _after_validation(state: RagExecutionState) -> Literal["result", "regenerate"]:
        return "regenerate" if state.get("needs_regeneration") else "result"

    def _allowed_calls(
        self, request: RagExecutionRequest, calls: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if not request.allowed_tool_ids:
            return ([], calls) if request.mode == "worker" else (calls, [])
        allowed_ids = set(request.allowed_tool_ids)
        runtime_tools = list(getattr(self._runtime, "tools", ()) or ())
        tool_map = {
            str(getattr(tool, "name", "")): tool
            for tool in [*self._tools, *runtime_tools]
            if getattr(tool, "name", None)
        }
        allowed: list[dict[str, Any]] = []
        refused: list[dict[str, Any]] = []
        for call in calls:
            tool = tool_map.get(str(call.get("name") or ""))
            qualified = _qualified_tool_id(tool, str(call.get("name") or ""))
            if qualified in allowed_ids:
                allowed.append(call)
            else:
                refused.append(call)
        return allowed, refused

    async def ainvoke(
        self,
        request: RagExecutionRequest,
        config: dict[str, Any] | None = None,
        context: Any = None,
    ) -> RagExecutionResult:
        initial_messages = [
            message for message in request.history if isinstance(message, BaseMessage)
        ]
        initial_messages.append(HumanMessage(content=request.objective))
        invocation: dict[str, Any] = {
            "request": request,
            "messages": initial_messages,
            "regeneration_count": 0,
            "retrieved": False,
            "tool_rounds": 0,
            "runtime_context": dict(context) if isinstance(context, Mapping) else {},
        }
        run_config = dict(config or {})
        if self._checkpointer is not None:
            # This reusable graph is invoked as its own root graph, not as a
            # compiled child.  Give a standalone invocation an isolated
            # checkpoint thread rather than requiring callers to know its
            # private persistence key.
            configurable = dict(run_config.get("configurable") or {})
            configurable.setdefault("thread_id", f"rag-execution:{uuid4().hex}")
            run_config["configurable"] = configurable
        kwargs: dict[str, Any] = {"config": run_config}
        if context is not None:
            kwargs["context"] = context
        state = await self._compiled.ainvoke(invocation, **kwargs)
        result = state.get("result")
        if not isinstance(result, RagExecutionResult):  # pragma: no cover - defensive
            raise RuntimeError("RAG execution produced no validated result")
        return result


class RagExecutionGraphFactory:
    """Compatibility adapter for callers not yet wired to the graph directly."""

    def __init__(
        self,
        *,
        runtime: Any,
        grounded_answer_gate: GroundedAnswerGate,
        settings: Any,
        checkpointer: Any | None = None,
    ) -> None:
        self._graph = RagExecutionGraph(
            runtime=runtime,
            grounded_answer_gate=grounded_answer_gate,
            settings=settings,
            checkpointer=checkpointer,
        )
        self.build_count = 1

    @property
    def compile_count(self) -> int:
        return self._graph.compile_count

    def build(self) -> RagExecutionGraph:
        """Return the one graph. It never compiles a per-worker topology."""
        return self._graph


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
        force_final = int((state or {}).get("tool_rounds") or 0) >= max_rounds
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
                    "agentic_images": _dict_records((state or {}).get("images")),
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

    async def execute_tools(
        self,
        request: RagExecutionRequest,
        tool_calls: list[dict[str, Any]],
        state: RagExecutionState,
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

        runtime_context = dict(state.get("runtime_context") or {})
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
            tool_map = await ensure_agent_tool_map(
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
    update: dict[str, Any] = {"evidence_payloads": [dict(payload)]}
    artifacts = _dict_records(payload.get("artifacts"))
    images = _dict_records(payload.get("images"))
    if artifacts:
        update["artifacts"] = artifacts
    if images:
        update["images"] = images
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
) -> SimpleNamespace:
    return SimpleNamespace(
        answer=answer,
        validation=validation,
        regenerated=regenerated,
        claim_count=len(answer.claims),
        cited_claim_count=sum(bool(claim.evidence_ids) for claim in answer.claims),
        ambiguous_evidence_id_count=ambiguous_evidence_id_count,
        outcome=outcome,
    )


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
    return "regenerated" if getattr(finalization, "regenerated", False) else "accepted"


def _render(answer: GroundedAnswer, evidence: EvidencePack) -> str:
    if answer.abstained:
        return render_grounded_answer(answer, evidence, text=answer.raw_text)
    if not answer.claims:
        return str(answer.raw_text or "")
    return render_grounded_answer(answer, evidence, text=answer.raw_text)
