"""One RAG execution and grounding implementation.

Top-level RAG and Planning RAG workers run the *same* compiled graph. Two
implementations were how one path could quietly skip validation, so there is no
inline special case here and no rollout branch that turns grounding off.

The model drives retrieval. It calls the document tools, reads what came back,
and calls again until it is ready to answer — the graph does not retrieve once
up front and hand the model a fixed pack, because which documents matter is
something only the answer-in-progress knows.

Grounding runs for every result, including a retrieval that returned nothing.
Validation reports; it does not rewrite. A zero-evidence answer may ask a
bounded clarifying question, and it may not make a source-backed claim --
enforced by neutralizing any citation the server cannot resolve, not by
replacing the answer after the reader has already seen it. There is
deliberately no regeneration edge and no abstention node: a draft that can be
replaced wholesale cannot be streamed.

Evidence identity is server-owned: IDs come from a per-run allocator, and a
duplicate or ambiguous ID fails validation rather than silently selecting the
first match.

The topology is compiled once per workflow construction. Everything
authenticated -- tools, credentials, messages, the evidence allocator, and
state -- is created per invocation and reaches nodes through the invocation
scope, never through a value captured at compile time.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, NotRequired

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.config import get_config
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import TypedDict

from app.ai.workflow.contracts import WorkerScopeMode, with_stated_scope
from app.ai.workflow.execution_budget import (
    OUT_OF_CALLS_TEXT,
    ExecutionBudgetAccountant,
    ExecutionBudgetLimits,
    ExecutionBudgetState,
    WorkerAllowance,
)
from app.core.background_context import current_lease
from app.core.turn_budget import (
    TurnBudgetSpent,
    current_turn_budget,
    writing_the_answer,
)
from app.observability.routing import get_routing_metrics_recorder
from app.services.rag_grounding import (
    EvidencePack,
    GroundedAnswer,
    GroundedAnswerGate,
    GroundedFinalization,
    merge_evidence_payloads,
    render_grounded_answer,
)

logger = logging.getLogger(__name__)

#: Returned in place of a refused retrieval. Phrased as a state of the world:
#: an error-shaped answer invites the model to retry the same call.
_BUDGET_REFUSAL_TEXT = (
    "Evidence gathering has ended for this execution epoch, so this retrieval "
    "was not run. Answer now from the evidence already gathered, and say "
    "plainly what remains unknown."
)

__all__ = [
    "EvidenceIdAllocator",
    "RagExecutionGraph",
    "RagExecutionRequest",
    "RagExecutionResult",
    "RagGroundingReport",
    "RagInvocationScope",
    "RagModelTurn",
    "RagToolOutcome",
    "ProductionRagRuntime",
    "merge_turn_evidence",
]

RagMode = Literal["public", "worker"]
GroundingOutcome = Literal["accepted", "accepted_with_findings", "clarification"]

_DEFAULT_MAX_TOOL_ITERATIONS = 8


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

    def resume_after(self, payloads: Sequence[Mapping[str, Any]]) -> None:
        """Leave out every id an earlier process already issued in this run."""
        for payload in payloads:
            for record in payload.get("records") or ():
                issued = str(record.get("evidence_id") or "")
                self._issued.add(issued)
                number = issued.removeprefix(self._prefix)
                if number.isdecimal():
                    self._next = max(self._next, int(number) + 1)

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
    persona: str | None = None
    model_request: dict[str, Any] | None = None
    history: list[Any] = Field(default_factory=list)
    scope_mode: WorkerScopeMode = "inherit"
    allowed_tool_ids: tuple[str, ...] = ()
    #: A worker's share of its parent's budget.
    allowance: WorkerAllowance | None = None
    hitl_policy: dict[str, Any] = Field(default_factory=dict)
    attachments: list[Any] = Field(default_factory=list)
    mode: RagMode = "public"
    dispatch_id: str | None = None
    task_id: str | None = None
    parent_context: dict[str, Any] = Field(default_factory=dict)
    # Carried in rather than read from process memory: a Continue may be served
    # by a worker that never ran the previous epoch, and an absent budget there
    # would look exactly like a fresh turn with a full quota.
    execution_budget: dict[str, Any] | None = None
    # The key research accounting is stored under (R4). Without it a RAG turn's
    # tool calls would fall back to conversation scoping and share a bucket
    # with any other turn in flight for the same conversation.
    logical_turn_id: str | None = None
    # What a write's receipt is recorded under.
    thread_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _read_unmarked_scope(cls, data: Any) -> Any:
        return with_stated_scope(data)

    @property
    def has_no_tools(self) -> bool:
        return self.scope_mode != "inherit" and not self.allowed_tool_ids


class RagModelTurn(BaseModel):
    """One RAG model turn: either tool calls or a final answer.

    A turn carrying tool calls is not an answer. Grounding it would validate a
    message the model must still pair with its own tool results.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    text: str = ""
    tool_calls: tuple[dict[str, Any], ...] = ()
    answer: GroundedAnswer | None = None


class RagToolOutcome(BaseModel):
    """What one round of server-executed RAG tool calls produced."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    tool_messages: tuple[Any, ...] = ()
    evidence_payloads: tuple[dict[str, Any], ...] = ()
    artifacts: tuple[dict[str, Any], ...] = ()
    images: tuple[dict[str, Any], ...] = ()
    #: One of the calls may have changed something, and nobody knows whether it did.
    mutation_outcome_unknown: bool = False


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
    tool_iterations: int = 0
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
    dispatch_id: str | None = None
    task_id: str | None = None
    execution_budget: dict[str, Any] = Field(default_factory=dict)
    mutation_outcome_unknown: bool = False


@dataclass
class RagInvocationScope:
    """Per-invocation collaborators for one RAG run.

    Nothing here may be captured at compile time. The allocator in particular
    is what makes an evidence ID mean one record for one run; sharing it across
    runs would let one caller's ``E1`` resolve to another's document.
    """

    request: RagExecutionRequest
    allocator: EvidenceIdAllocator = field(default_factory=EvidenceIdAllocator)
    #: Budget and provider facts from the model attempt that just ran. The tool
    #: round reads them so a provider fallback is not metered against the
    #: provider that failed.
    turn_metadata: dict[str, Any] = field(default_factory=dict)
    #: What this run has used so far. Kept here as well as in the graph's state,
    #: which is lost with a run that fails.
    budget: ExecutionBudgetState | None = None


def _empty_evidence_pack() -> EvidencePack:
    """An explicitly empty pack, for a run whose model retrieved nothing."""
    return EvidencePack(records=(), token_count=0, omitted_count=0)


def _extend_dicts(
    existing: list[dict[str, Any]] | None,
    update: list[dict[str, Any]] | dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Append-only reducer for records several tool rounds contribute to."""
    merged = list(existing or [])
    if update is None:
        return merged
    if isinstance(update, dict):
        merged.append(update)
        return merged
    merged.extend(update)
    return merged


class RagExecutionState(TypedDict):
    """Private state of one RAG run. Never shared across users or requests."""

    request: RagExecutionRequest
    messages: Annotated[list[BaseMessage], add_messages]
    evidence_payloads: Annotated[list[dict[str, Any]], _extend_dicts]
    artifacts: Annotated[list[dict[str, Any]], _extend_dicts]
    images: Annotated[list[dict[str, Any]], _extend_dicts]
    evidence: NotRequired[EvidencePack | None]
    ambiguous_evidence_id_count: NotRequired[int]
    answer: NotRequired[GroundedAnswer | None]
    tool_iterations: NotRequired[int]
    # Last write wins, which is what a linear loop wants: each node hands the
    # next one the counters as they stand.
    execution_budget: NotRequired[ExecutionBudgetState | None]
    finalization: NotRequired[Any]
    result: NotRequired[RagExecutionResult | None]
    mutation_outcome_unknown: NotRequired[bool]


# A run that another process took over reads its state from a checkpoint, whose
# serializer hands back this module's own types as plain data. Each reader below
# accepts both, so the serializer's allowlist does not have to grow.


def _request_of(state: RagExecutionState, scope: RagInvocationScope | None) -> RagExecutionRequest:
    """The request, from the caller that is running now rather than from the record.

    Its history holds messages, and those do not survive being dumped.
    """
    request = state["request"]
    if isinstance(request, RagExecutionRequest):
        return request
    if scope is None:  # pragma: no cover - every caller goes through ``ainvoke``
        raise RuntimeError("A resumed RAG run has no invocation scope")
    return scope.request


def _evidence_of(state: RagExecutionState) -> EvidencePack | None:
    evidence = state.get("evidence")
    if evidence is None or isinstance(evidence, EvidencePack):
        return evidence
    return merge_turn_evidence(state.get("evidence_payloads") or [])[0]


def _typed(value: Any, model: type[BaseModel]) -> Any:
    return model.model_validate(value) if isinstance(value, Mapping) else value


class RagExecutionGraph:
    """The one compiled RAG topology, shared by public and worker callers.

    Compiled once at construction. ``compile_count`` is asserted by the
    cutover tests: a second compile would mean the two entry points had drifted
    back into two graphs.
    """

    def __init__(
        self,
        *,
        runtime: Any,
        grounded_answer_gate: GroundedAnswerGate,
        settings: Any,
    ) -> None:
        self._runtime = runtime
        self._gate = grounded_answer_gate
        self._settings = settings
        self.compile_count = 0
        self._compiled = self._compile()

    # -- topology --------------------------------------------------------

    def _compile(self) -> Any:
        graph = StateGraph(RagExecutionState)

        graph.add_node("rag_model", self._rag_model)
        graph.add_node("rag_tools", self._rag_tools)
        graph.add_node("collect_rag_outputs", self._collect_outputs)
        graph.add_node("validate_grounding", self._validate)
        graph.add_node("package_rag_result", self._package)

        graph.add_edge(START, "rag_model")
        graph.add_conditional_edges(
            "rag_model",
            self._after_model,
            {"tools": "rag_tools", "validate": "validate_grounding"},
        )
        graph.add_edge("rag_tools", "collect_rag_outputs")
        graph.add_edge("collect_rag_outputs", "rag_model")
        # No regeneration edge and no abstention node: validation records what
        # it found and the same answer is packaged, so the answer can stream.
        graph.add_edge("validate_grounding", "package_rag_result")
        graph.add_edge("package_rag_result", END)

        self.compile_count += 1
        return graph.compile()

    def _accountant(self, state: RagExecutionState) -> ExecutionBudgetAccountant:
        """This run's accountant, rebuilt per node from the carried counters.

        The graph is compiled once and shared by every caller, so per-run state
        cannot live on ``self``. It lives in the graph state instead, and each
        node returns the counters it advanced.
        """
        carried = _typed(state.get("execution_budget"), ExecutionBudgetState)
        if carried is None:
            raw = _request_of(state, self._scope()).execution_budget
            if isinstance(raw, dict):
                try:
                    carried = ExecutionBudgetState.model_validate(raw)
                except Exception:
                    logger.warning("Ignored an unreadable carried RAG execution budget")
        scope = self._scope()
        accountant = ExecutionBudgetAccountant(
            limits=ExecutionBudgetLimits.from_settings(self._settings),
            state=carried,
            allowance=_request_of(state, scope).allowance,
            turn=current_turn_budget(),
        )
        if scope is not None:
            scope.budget = accountant.state
        return accountant

    @property
    def max_tool_iterations(self) -> int:
        return int(
            getattr(self._settings, "rag_max_tool_iterations", _DEFAULT_MAX_TOOL_ITERATIONS)
            or _DEFAULT_MAX_TOOL_ITERATIONS
        )

    # -- invocation ------------------------------------------------------

    async def ainvoke(
        self,
        request: RagExecutionRequest,
        *,
        config: dict[str, Any] | None = None,
        scope: RagInvocationScope | None = None,
    ) -> RagExecutionResult:
        """Run one RAG turn and return its validated result.

        ``scope`` is built here rather than accepted from a caller by default,
        so a fresh evidence allocator per run is the path of least resistance.
        """
        invocation = scope or RagInvocationScope(request=request)
        state = await self._compiled.ainvoke(
            {
                "request": request,
                "messages": [],
                "evidence_payloads": [],
                "artifacts": [],
                "images": [],
            },
            config=self._config_with_scope(config, invocation),
        )
        result = _typed(state.get("result"), RagExecutionResult)
        if not isinstance(result, RagExecutionResult):  # pragma: no cover - defensive
            raise RuntimeError("RAG execution produced no validated result")
        return result

    @staticmethod
    def _config_with_scope(
        config: dict[str, Any] | None, invocation: RagInvocationScope
    ) -> dict[str, Any]:
        """Carry the invocation scope on the run config, never in state.

        State is checkpointed; the allocator and the authenticated request are
        not things a checkpoint may hold.
        """
        merged = dict(config or {})
        configurable = dict(merged.get("configurable") or {})
        configurable["rag_invocation_scope"] = invocation
        merged["configurable"] = configurable
        return merged

    @staticmethod
    def _scope() -> RagInvocationScope | None:
        """Read the invocation scope from the live run config.

        Reading it here rather than accepting it as a node argument keeps the
        node signatures free of framework injection, which ``from __future__
        import annotations`` makes unreliable.
        """
        try:
            config = get_config()
        except RuntimeError:  # pragma: no cover - node called outside a run
            return None
        if not isinstance(config, Mapping):
            return None
        configurable = config.get("configurable")
        if not isinstance(configurable, Mapping):
            return None
        scope = configurable.get("rag_invocation_scope")
        return scope if isinstance(scope, RagInvocationScope) else None

    # -- nodes -----------------------------------------------------------

    async def _rag_model(self, state: RagExecutionState) -> dict[str, Any]:
        """One model turn. Tool calls and a final answer are different things."""
        scope = self._scope()
        accountant = self._accountant(state)
        turn = await self._model_turn(state, scope, accountant)

        message = AIMessage(
            content=turn.text,
            tool_calls=[dict(call) for call in turn.tool_calls] if turn.tool_calls else [],
        )
        update: dict[str, Any] = {"messages": [message], "execution_budget": accountant.state}
        if not turn.tool_calls:
            update["answer"] = turn.answer if turn.answer is not None else GroundedAnswer()
        return update

    async def _model_turn(
        self,
        state: RagExecutionState,
        scope: RagInvocationScope | None,
        accountant: ExecutionBudgetAccountant,
    ) -> RagModelTurn:
        """The model's turn, or the server's own statement when no call is left.

        A retry can find that the turn has only its last call left. That one is for
        the answer, so the same step is then taken again as the answer. When that
        is refused as well there is nothing left, and the next look says so.
        """
        request = _request_of(state, scope)
        while (decision := accountant.note_model_call()).allowed:
            # The RAG agent already has this seam: it maps to ``disable_tools``
            # on the model binding, so the reserved answer call cannot ask for
            # another retrieval however the prompt reads.
            final = decision.tools_suppressed or bool(state.get("mutation_outcome_unknown"))
            try:
                with writing_the_answer(final and accountant.writes_the_answer):
                    return _as_model_turn(
                        await self._runtime.model_turn(
                            request,
                            messages=list(state.get("messages") or []),
                            evidence=_evidence_of(state),
                            scope=scope,
                            force_final=final or request.has_no_tools,
                        )
                    )
            except TurnBudgetSpent:
                accountant.force_answer("model_calls")
        return RagModelTurn(
            text=OUT_OF_CALLS_TEXT, answer=GroundedAnswer(raw_text=OUT_OF_CALLS_TEXT)
        )

    def _after_model(self, state: RagExecutionState) -> str:
        """Route on the model's own last message, not on a counter.

        The iteration ceiling is a backstop: exceeding it forces validation of
        whatever the model has said rather than looping forever.
        """
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        tool_calls = getattr(last, "tool_calls", None) or []
        if not tool_calls:
            return "validate"
        if state.get("mutation_outcome_unknown"):
            return "validate"
        budget = _typed(state.get("execution_budget"), ExecutionBudgetState)
        if budget is not None and budget.forced_synthesis:
            # The answer call was already reserved and made tool-free. Anything
            # it still asked for is not going to run, so validate what it said.
            logger.info("RAG execution budget spent; validating the reserved answer")
            return "validate"
        if int(state.get("tool_iterations") or 0) >= self.max_tool_iterations:
            logger.info("RAG tool iterations exhausted; forcing grounding validation")
            return "validate"
        return "tools"

    async def _rag_tools(self, state: RagExecutionState) -> dict[str, Any]:
        """Execute the model's tool calls through the server-owned executor.

        No generic exception boundary here: ``GraphBubbleUp`` and
        ``GraphInterrupt`` must cross unchanged, or an approval pause becomes a
        tool error and the turn answers without the human.
        """
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        tool_calls = [dict(call) for call in (getattr(last, "tool_calls", None) or [])]

        # Scope before budget and approval: an unauthorized call neither
        # spends the budget nor reaches a human, because approving it would
        # not make it authorized.
        scope = self._scope()
        request = _request_of(state, scope)
        tool_calls, refused = _split_out_of_scope_calls(request, tool_calls)
        if scope is not None:
            scope.allocator.resume_after(state.get("evidence_payloads") or [])

        accountant = self._accountant(state)
        affordable: list[dict[str, Any]] = []
        for call in tool_calls:
            if (await accountant.spend_tool_call()).allowed:
                affordable.append(call)
            else:
                # Paired, not dropped. A transcript with an unanswered tool call
                # is rejected by the provider, so refusing without answering
                # turns a budget stop into an error on the very next call.
                refused.append(
                    ToolMessage(
                        content=_BUDGET_REFUSAL_TEXT,
                        tool_call_id=str(call.get("id") or ""),
                        name=str(call.get("name") or "tool"),
                        status="success",
                    )
                )

        outcome = (
            _as_tool_outcome(
                await self._runtime.execute_tools(
                    request,
                    tool_calls=affordable,
                    iteration=int(state.get("tool_iterations") or 0),
                    scope=scope,
                )
            )
            if affordable
            else RagToolOutcome()
        )
        return {
            "messages": [*outcome.tool_messages, *refused],
            "evidence_payloads": [dict(payload) for payload in outcome.evidence_payloads],
            "artifacts": [dict(artifact) for artifact in outcome.artifacts],
            "images": [dict(image) for image in outcome.images],
            "execution_budget": accountant.state,
            "mutation_outcome_unknown": outcome.mutation_outcome_unknown,
        }

    async def _collect_outputs(self, state: RagExecutionState) -> dict[str, Any]:
        """Merge every pack this run produced through the typed reducer."""
        payloads = [
            payload
            for payload in (state.get("evidence_payloads") or [])
            if isinstance(payload, dict)
        ]
        evidence, ambiguous = merge_turn_evidence(payloads)
        return {
            "evidence": evidence,
            "ambiguous_evidence_id_count": ambiguous,
            "tool_iterations": int(state.get("tool_iterations") or 0) + 1,
        }

    async def _validate(self, state: RagExecutionState) -> dict[str, Any]:
        """Validate every result. There is no path that skips this node."""
        evidence = _evidence_of(state) or _empty_evidence_pack()
        answer = _typed(state.get("answer"), GroundedAnswer) or GroundedAnswer()

        finalization = await self._gate.finalize_answer(
            evidence=evidence,
            answer=answer,
            ambiguous_evidence_id_count=int(state.get("ambiguous_evidence_id_count") or 0),
        )
        return {"answer": finalization.answer, "finalization": finalization}

    async def _package(self, state: RagExecutionState) -> dict[str, Any]:
        request = _request_of(state, self._scope())
        evidence = _evidence_of(state) or _empty_evidence_pack()
        finalization = _typed(state.get("finalization"), GroundedFinalization)
        answer = _typed(state.get("answer"), GroundedAnswer) or GroundedAnswer()

        outcome = _outcome_for(finalization, answer, evidence)
        # Grounding is record-only, so this is the signal that tells an operator
        # whether validation is finding problems at all. `abstained` never
        # rises: nothing withholds an answer any more.
        get_routing_metrics_recorder().grounding_outcome(outcome=outcome)
        content = _render(answer, evidence)
        report = RagGroundingReport(
            validated=True,
            outcome=outcome,
            regeneration_count=0,
            claim_count=getattr(finalization, "claim_count", len(answer.claims)),
            cited_claim_count=getattr(
                finalization,
                "cited_claim_count",
                sum(bool(claim.evidence_ids) for claim in answer.claims),
            ),
            evidence_id_count=len(evidence.evidence_ids),
            ambiguous_evidence_id_count=int(state.get("ambiguous_evidence_id_count") or 0),
            tool_iterations=int(state.get("tool_iterations") or 0),
            reason_codes=tuple(
                getattr(getattr(finalization, "validation", None), "reason_codes", ())
            ),
        )
        result = RagExecutionResult(
            content=content,
            abstained=False,
            grounding=report,
            evidence_ids=_evidence_ids(evidence),
            evidence=_evidence_records(evidence),
            artifacts=tuple(
                artifact
                for artifact in (state.get("artifacts") or [])
                if isinstance(artifact, dict)
            ),
            images=tuple(image for image in (state.get("images") or []) if isinstance(image, dict)),
            mode=request.mode,
            dispatch_id=request.dispatch_id,
            task_id=request.task_id,
            execution_budget=_budget_snapshot(
                _typed(state.get("execution_budget"), ExecutionBudgetState)
            ),
            mutation_outcome_unknown=bool(state.get("mutation_outcome_unknown")),
        )
        return {"result": result}


def _budget_snapshot(state: Any) -> dict[str, Any]:
    """The budget as the caller stores it, or an empty dict when unused."""
    if isinstance(state, ExecutionBudgetState):
        return state.model_dump(mode="json")
    return {}


def _as_model_turn(value: Any) -> RagModelTurn:
    """Accept a typed turn, or a bare answer from a runtime that has none."""
    if isinstance(value, RagModelTurn):
        return value
    if isinstance(value, GroundedAnswer):
        return RagModelTurn(text=str(value.raw_text or ""), answer=value)
    if value is None:
        return RagModelTurn()
    raise TypeError(f"RAG runtime returned an unsupported model turn: {type(value).__name__}")


def _as_tool_outcome(value: Any) -> RagToolOutcome:
    if isinstance(value, RagToolOutcome):
        return value
    if value is None:
        return RagToolOutcome()
    if isinstance(value, Mapping):
        return RagToolOutcome(**value)
    raise TypeError(f"RAG runtime returned an unsupported tool outcome: {type(value).__name__}")


def _evidence_ids(evidence: EvidencePack) -> tuple[str, ...]:
    """Evidence IDs in the order the server produced them.

    ``EvidencePack.evidence_ids`` is a frozenset, so reading it directly would
    make the reported order arbitrary between runs.
    """
    return tuple(record.evidence_id for record in evidence.records or ())


def _evidence_records(evidence: EvidencePack) -> tuple[dict[str, Any], ...]:
    """Server-produced evidence records, JSON-safe and citation-addressable."""
    payload = evidence.to_dict()
    records = payload.get("records") if isinstance(payload, Mapping) else None
    if not isinstance(records, list):
        return ()
    return tuple(dict(record) for record in records if isinstance(record, Mapping))


def _outcome_for(
    finalization: Any, answer: GroundedAnswer, evidence: EvidencePack
) -> GroundingOutcome:
    """Name what validation decided.

    ``clarification`` is a real outcome: with no evidence retrieved and nothing
    asserted, asking the user a bounded question is the correct grounded
    response. ``accepted_with_findings`` means validation recorded something —
    a density shortfall, an unresolvable id — that the reader is protected from
    at the citation level rather than by suppressing the answer.
    """
    if not answer.claims and not evidence.records and (answer.raw_text or "").strip():
        return "clarification"
    validation = getattr(finalization, "validation", None)
    return "accepted" if getattr(validation, "valid", True) else "accepted_with_findings"


def _render(answer: GroundedAnswer, evidence: EvidencePack) -> str:
    if answer.abstained:
        return render_grounded_answer(answer, evidence, text=answer.raw_text)
    if not answer.claims:
        return str(answer.raw_text or "")
    return render_grounded_answer(answer, evidence, text=answer.raw_text)


class ProductionRagRuntime:
    """The model and tool halves of production RAG, behind the graph protocol.

    This is an adapter, not a second implementation. Retrieval, evidence
    packing, and citation identity stay in the server-owned helpers the RAG
    agent already uses; what changes is who drives the loop — the compiled
    graph rather than a hand-rolled node pair.

    Non-search tool calls run through the common execution pipeline for the
    same reason every other specialist does: the execution context, artifact
    and image records, blob offloading, and error normalization all live there.
    """

    def __init__(
        self, *, rag_agent: Any, agent_lookup: Any, settings: Any, receipt_service: Any = None
    ) -> None:
        self._rag_agent = rag_agent
        self._agent_lookup = agent_lookup
        self._settings = settings
        self._receipt_service = receipt_service

    async def model_turn(
        self,
        request: RagExecutionRequest,
        *,
        messages: Sequence[Any],
        evidence: Any,
        scope: RagInvocationScope | None = None,
        force_final: bool = False,
    ) -> RagModelTurn:
        """One RAG model call.

        A response carrying tool calls is returned as tool calls only. Parsing
        it as an answer would ground a message the model must still pair with
        its own tool results.

        ``force_final`` reaches the agent as ``rag_force_final_response``, which
        is the flag it already maps to ``disable_tools`` on the model binding.
        Reusing it rather than adding a second switch keeps one answer to "may
        this call use tools".
        """
        from app.ai.schemas import AgentMessage, MessageRole
        from app.services.rag_grounding import parse_grounded_answer

        run_config = None
        if request.mode == "worker":
            from app.ai.workflow.specialists import planning_worker_run_config

            run_config = planning_worker_run_config(
                agent_id="rag_agent",
                dispatch_id=request.dispatch_id,
                task_id=request.task_id,
            )

        question = request.objective
        if request.mode == "worker" and request.parent_context:
            from app.ai.workflow.specialists import render_parent_context

            question = f"{render_parent_context(request.parent_context)}\n\n{question}"
        agent_message = AgentMessage(
            role=MessageRole.USER,
            content=request.objective,
            metadata={
                "persona": request.persona,
                "history": list(request.history),
                "original_query": question,
                "rag_tool_messages": list(messages),
                "model_request": request.model_request,
                "user_id": request.user_id,
                "device_id": request.device_id,
                "rag_force_final_response": bool(force_final),
                "run_config": run_config,
                # Offer only in-scope tools; ``_rag_tools`` still refuses any
                # call outside the scope, since a bound set can be widened.
                "allowed_tool_ids": tuple(request.allowed_tool_ids),
            },
            attachments=list(request.attachments),
        )
        response = await self._rag_agent.process_message(agent_message, request.conversation_id)

        tool_calls = tuple(response.message.tool_calls or ())
        if tool_calls:
            self._record_turn_metadata(scope, response)
            return RagModelTurn(text="", tool_calls=tool_calls)

        self._record_turn_metadata(scope, response)
        text = str(response.message.content or "")
        return RagModelTurn(text=text, answer=parse_grounded_answer(text))

    async def execute_tools(
        self,
        request: RagExecutionRequest,
        *,
        tool_calls: Sequence[dict[str, Any]],
        iteration: int,
        scope: RagInvocationScope | None = None,
    ) -> RagToolOutcome:
        """Execute one round of the model's tool calls.

        No generic exception boundary: an approval interrupt raised inside the
        pipeline is control flow and must reach the parent graph unchanged.
        """
        from langchain_core.messages import ToolMessage

        from app.ai.rag_tool_actions import (
            canonicalize_rag_tool_call,
            execute_rag_search_tool_call,
            fit_rag_tool_message_content,
        )
        from app.ai.tool_context import tool_execution_context
        from app.ai.tool_execution import ensure_agent_tool_map, execute_tool_calls
        from app.ai.utils import normalize_tool_call

        normalized = [canonicalize_rag_tool_call(normalize_tool_call(call)) for call in tool_calls]
        turn = _turn_metadata(scope)
        budget = _EvidenceBudget.from_metadata(turn, rag_agent=self._rag_agent)
        context: dict[str, Any] = dict(turn.get("context") or {})

        tool_messages: list[Any] = []
        evidence_payloads: list[dict[str, Any]] = []
        artifacts: list[dict[str, Any]] = []
        images: list[dict[str, Any]] = []

        outcome_unknown = False
        non_search = [call for call in normalized if call.get("name") != "search_documents"]
        non_search_outputs: dict[str, dict[str, Any]] = {}
        if non_search:
            agent = self._agent_lookup(request)
            tool_map = (
                await ensure_agent_tool_map(
                    agent,
                    conversation_id=request.conversation_id,
                    user_id=request.user_id,
                    device_id=request.device_id,
                )
                if agent is not None
                else {}
            )
            runnable, refused = await _split_gated_calls(request, non_search, tool_map)
            non_search_outputs.update(refused)
            guarded = self._guarded_execution(request, agent, tool_map)
            runnable, recorded = await _split_recorded_calls(runnable, tool_map)
            for call in recorded:
                message = await guarded.run_call(call)
                non_search_outputs[str(call.get("id") or "")] = {
                    "content": message.content,
                    "refused": message.status == "error",
                }
            artifacts.extend(guarded.artifacts)
            images.extend(guarded.images)
            outcome_unknown = guarded.mutation_outcome_unknown
            outputs: list[dict[str, Any]] = []
            if runnable:
                with tool_execution_context(
                    request.conversation_id,
                    request.user_id,
                    _agent_key(agent),
                    request.device_id,
                    rich_response_capable=True,
                    logical_turn_id=request.logical_turn_id,
                ):
                    outputs, produced_artifacts, produced_images = await execute_tool_calls(
                        tool_calls=runnable,
                        tool_map=tool_map,
                        capture_images=True,
                        device_id=request.device_id,
                        agent=agent,
                        conversation_id=request.conversation_id,
                        user_id=request.user_id,
                        # The policy ``_split_gated_calls`` judged with, so a
                        # tool recovered during execution is judged the same way.
                        hitl_policy=_rag_policy(request),
                    )
                artifacts.extend(produced_artifacts)
                images.extend(produced_images)
            for output in outputs:
                call_id = str(output.get("tool_call_id") or "")
                if call_id:
                    non_search_outputs[call_id] = output

        for call in normalized:
            call_id = str(call.get("id") or "")
            name = str(call.get("name") or "")

            if name != "search_documents":
                stored = non_search_outputs.get(call_id)
                content = (
                    str(stored.get("content") or "")
                    if stored is not None
                    else f"Error: Tool {name} not found"
                )
                fitted, consumed, omitted = fit_rag_tool_message_content(
                    content=content,
                    allowance=budget.allowance_for(name),
                    token_counter=budget.token_counter,
                    provider=budget.provider,
                    model=budget.model,
                    tool_call_id=call_id,
                    tool_name=name,
                )
                budget.consume(consumed)
                tool_messages.append(
                    ToolMessage(
                        content=fitted,
                        tool_call_id=call_id,
                        name=name,
                        status="error" if stored is None or _failed(stored) else "success",
                    )
                )
                if omitted:
                    logger.info("RAG tool %s output omitted for budget", name)
                continue

            search = await execute_rag_search_tool_call(
                rag_agent=self._rag_agent,
                tool_call=call,
                conversation_id=request.conversation_id,
                user_id=request.user_id,
                context=context,
                question=request.objective,
                max_agentic_images=int(getattr(self._settings, "agentic_rag_max_images", 6) or 6),
                allowance=budget.allowance_for(name),
                remaining_allowance=budget.remaining,
                evidence_token_counter=budget.token_counter,
                evidence_provider=budget.provider,
                evidence_model=budget.model,
                allocate_id=scope.allocator.allocate if scope else None,
            )
            budget.consume(search.consumed_tokens)
            artifacts.append(search.artifact)
            artifact = search.artifact if isinstance(search.artifact, dict) else {}
            pack = artifact.get("rag_evidence")
            if isinstance(pack, dict):
                evidence_payloads.append(pack)
            tool_messages.append(
                ToolMessage(
                    content=search.public_text,
                    tool_call_id=call_id,
                    name=name,
                    status="error" if artifact.get("status") == "error" else "success",
                )
            )

        images.extend(
            image for image in (context.get("agentic_images") or []) if isinstance(image, dict)
        )
        return RagToolOutcome(
            tool_messages=tuple(tool_messages),
            evidence_payloads=tuple(evidence_payloads),
            artifacts=tuple(artifacts),
            images=tuple(images),
            mutation_outcome_unknown=outcome_unknown,
        )

    def _guarded_execution(
        self, request: RagExecutionRequest, agent: Any, tool_map: dict[str, Any]
    ) -> Any:
        """The specialists' own path for a call that may change something."""
        from app.ai.tool_execution import ensure_agent_tool_map
        from app.ai.workflow.background_tools import BackgroundToolGate
        from app.ai.workflow.middleware import (
            SpecialistToolScope,
            ToolExecutionMiddleware,
            _mcp_manager,
        )

        scope = SpecialistToolScope(
            agent=agent,
            agent_key=_agent_key(agent),
            conversation_id=request.conversation_id,
            user_id=request.user_id,
            device_id=request.device_id,
            receipt_service=self._receipt_service,
            thread_id=request.thread_id,
            turn_id=request.logical_turn_id,
            dispatch_id=request.dispatch_id,
            task_id=request.task_id or "rag_agent",
        )
        scope.offer(list(tool_map.values()))

        async def tools() -> list[Any]:
            current = await ensure_agent_tool_map(
                agent,
                conversation_id=request.conversation_id,
                user_id=request.user_id,
                device_id=request.device_id,
            )
            return list(current.values())

        gate = None
        if current_lease() is not None:
            gate = BackgroundToolGate(
                scope=scope,
                tool_factory=tools,
                hitl_policy=_rag_policy(request),
                mcp_manager=_mcp_manager,
            )
        return ToolExecutionMiddleware(scope=scope, tool_factory=tools, gate=gate)

    @staticmethod
    def _record_turn_metadata(scope: RagInvocationScope | None, response: Any) -> None:
        """Carry the model attempt's budget/provider facts to the tool round.

        They belong to the attempt that just ran, not to the request, so a
        provider fallback does not leave the next round counting tokens
        against the provider that failed.
        """
        if scope is None:
            return
        metadata = getattr(response, "metadata", None)
        scope.turn_metadata = dict(metadata) if isinstance(metadata, dict) else {}


def _failed(output: dict[str, Any]) -> bool:
    """Whether the call behind ``output`` was refused or reported a failure."""
    render = output.get("render")
    return bool(output.get("refused")) or (
        isinstance(render, dict) and render.get("result_status") == "error"
    )


#: What the model reads for a call RAG refused because it needs a human. RAG
#: cannot pause for approval, so the call is answered rather than run.
RAG_APPROVAL_REFUSAL_TEXT = (
    "This tool requires the user's approval, which cannot be requested while "
    "answering from documents. It was not run. Answer without it, or tell the "
    "user which action needs their approval."
)


#: What the model reads for a call outside its dispatch scope. The same text
#: ``WorkerToolScopeMiddleware`` answers with, so a worker is refused the same
#: way whichever graph runs it.
RAG_SCOPE_REFUSAL_TEXT = "tool_not_authorized_for_this_worker"


def _split_out_of_scope_calls(
    request: RagExecutionRequest,
    calls: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[ToolMessage]]:
    """Separate calls inside ``request.allowed_tool_ids`` from paired refusals.

    An inherited scope is the agent's own, as it is for specialist workers
    (``specialists._worker_tool_scope``); any other mode is a real narrowing.
    Matching is by call name, like ``WorkerToolScopeMiddleware``'s refusal.
    """
    if request.scope_mode == "inherit":
        return calls, []
    listed = request.allowed_tool_ids if request.scope_mode == "allowlist" else ()
    allowed = frozenset(str(tool_id) for tool_id in listed)
    permitted: list[dict[str, Any]] = []
    refused: list[ToolMessage] = []
    for call in calls:
        name = str(call.get("name") or "")
        if name in allowed:
            permitted.append(call)
            continue
        refused.append(
            ToolMessage(
                content=RAG_SCOPE_REFUSAL_TEXT,
                tool_call_id=str(call.get("id") or ""),
                name=name or "tool",
                status="error",
            )
        )
    if refused:
        logger.info("RAG refused %d out-of-scope tool call(s)", len(refused))
    return permitted, refused


def _rag_policy(request: RagExecutionRequest) -> dict[str, Any]:
    """The approval policy this RAG run is judged under."""
    from app.ai.hitl_config import policy_from_context

    return policy_from_context({"hitl_policy": request.hitl_policy})


async def _split_gated_calls(
    request: RagExecutionRequest,
    calls: list[dict[str, Any]],
    tool_map: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Separate calls that may run from those the approval policy gates.

    The RAG graph has no approval interrupt, so a gated call is refused in band
    instead of executed: running it would bypass the policy every specialist
    enforces through ``ToolApprovalMiddleware``.
    """
    from app.ai.hitl_config import calls_requiring_approval
    from app.ai.workflow.middleware import _mcp_manager

    policy = _rag_policy(request)
    gated_ids = calls_requiring_approval(
        calls, policy=policy, tool_map=tool_map, mcp_manager=await _mcp_manager()
    )
    if not gated_ids:
        return calls, {}
    logger.info("RAG refused %d tool call(s) that require approval", len(gated_ids))
    refused = {
        call_id: {
            "tool_call_id": call_id,
            "name": str(call.get("name") or "tool"),
            "content": RAG_APPROVAL_REFUSAL_TEXT,
            "refused": True,
        }
        for call in calls
        if (call_id := str(call.get("id") or "")) in gated_ids
    }
    return [call for call in calls if str(call.get("id") or "") not in gated_ids], refused


async def _split_recorded_calls(
    calls: list[dict[str, Any]], tool_map: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate calls that only read from those a receipt must be written for."""
    from app.ai.hitl_config import resolve_call_identity
    from app.ai.workflow.middleware import SpecialistToolScope, _mcp_manager

    manager = await _mcp_manager()
    reads: list[dict[str, Any]] = []
    recorded: list[dict[str, Any]] = []
    for call in calls:
        identity = resolve_call_identity(call, tool_map=tool_map, mcp_manager=manager)
        writes = SpecialistToolScope.records(identity, tool_map.get(call.get("name")))
        (recorded if writes else reads).append(call)
    return reads, recorded


def _turn_metadata(scope: RagInvocationScope | None) -> dict[str, Any]:
    metadata = getattr(scope, "turn_metadata", None)
    return dict(metadata) if isinstance(metadata, dict) else {}


def _agent_key(agent: Any) -> str:
    return str(
        getattr(agent, "tool_state_key", None) or getattr(agent, "agent_config_key", None) or "rag"
    )


class _EvidenceBudget:
    """The evidence token allowance one RAG tool round may spend.

    Evidence packs fail closed on a missing allowance; non-pack results must
    not. "Absent" means the request budget never ran, so there is no
    authoritative remainder to enforce against, and bounding to zero would
    silently blank a tool result nobody metered.
    """

    #: Results whose model-visible text is server-generated and re-read after
    #: execution. Replacing one with a budget marker would discard feedback the
    #: model needs in order to stop retrying.
    UNBOUNDABLE = frozenset({"hand_off"})

    def __init__(
        self, *, allowance: int | None, token_counter: Any, provider: str, model: str
    ) -> None:
        self._authoritative = allowance is not None
        self.remaining = max(0, int(allowance or 0))
        self.token_counter = token_counter
        self.provider = provider
        self.model = model

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, Any], *, rag_agent: Any) -> _EvidenceBudget:
        from app.ai.token_counter import TokenCounter

        request_budget = metadata.get("request_budget") or {}
        allowance = (
            request_budget.get("evidence_token_allowance")
            if isinstance(request_budget, Mapping)
            else None
        )
        provider = str(metadata.get("provider") or "gemini")
        model = str(metadata.get("model") or "gemini-2.5-flash")

        counter: Any = TokenCounter()
        resolver = getattr(rag_agent, "_take_evidence_token_counter", None)
        if callable(resolver):
            try:
                counter = resolver(
                    metadata.get("evidence_tokenization"), provider=provider, model=model
                )
            except Exception:  # noqa: BLE001 - a counter is never worth failing a turn
                logger.exception("Failed to resolve ephemeral evidence counter")

        return cls(allowance=allowance, token_counter=counter, provider=provider, model=model)

    def allowance_for(self, tool_name: str) -> int | None:
        """The remainder this result may be bounded to, or None when unbounded."""
        if not self._authoritative or tool_name in self.UNBOUNDABLE:
            return None
        return self.remaining

    def consume(self, tokens: int) -> None:
        self.remaining = max(0, self.remaining - int(tokens or 0))
