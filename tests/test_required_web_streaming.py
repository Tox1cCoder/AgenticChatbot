from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph

from app.ai.web_research.contracts import PageOpenResult, ProviderSource
from app.ai.web_research.providers import ProviderFailure, ProviderResolver
from app.ai.web_research.service import WebResearchService
from app.ai.web_tools import create_web_open_tool, create_web_search_tool
from app.ai.workflow.finalization import OutputValidator
from app.services.event_streaming.events import (
    ANSWER_ATTEMPT_KEY,
    ANSWER_VISIBILITY_KEY,
    SubagentRef,
    make_event,
)
from app.services.event_streaming.graph_public_projection import (
    GraphPublicStreamProjector,
    StreamProjectionContext,
    flush_answer_text,
    publishes_answer_at_terminal,
)
from app.services.event_streaming.langchain_v3 import V3ProtocolTranslator
from tests.test_specialist_subgraph_execution import _factory, _request, scripted_model

pytestmark = pytest.mark.usefixtures("no_tracing")


@pytest.fixture
def no_tracing(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")


def _projector() -> GraphPublicStreamProjector:
    return GraphPublicStreamProjector()


def test_web_tool_switches_answer_stream_to_terminal_buffering() -> None:
    projector = _projector()
    context = StreamProjectionContext(user_text="What is the current release?")

    tool_events = list(
        projector.map_event(
            make_event(
                "tool_call_available",
                sequence=1,
                tool_call_id="call-1",
                tool_name="web_search",
                data={"args": {"query": "current release"}},
            ),
            context,
        )
    )
    answer_events = list(
        projector.map_event(
            make_event("message_delta", sequence=2, data={"text": "uncited draft"}),
            context,
        )
    )

    assert [event.type for event in tool_events] == ["answer_preview", "tool_call_available"]
    assert context.requires_web is True
    assert answer_events == []
    assert list(flush_answer_text(context)) == []


def test_non_web_answer_keeps_normal_streaming() -> None:
    events = list(
        _projector().map_event(
            make_event(
                "message_delta",
                sequence=1,
                data={"text": "ordinary answer"},
                metadata=_attempt("answer", "a1"),
            ),
            StreamProjectionContext(),
        )
    )

    assert events[0].data["text"] == "ordinary answer"


# ----------------------------------------------------------------------
# answer visibility: only a runtime-admitted model attempt may publish text
# ----------------------------------------------------------------------


def _attempt(visibility: str | None, attempt_id: str | None) -> dict:
    metadata = {}
    if visibility is not None:
        metadata[ANSWER_VISIBILITY_KEY] = visibility
    if attempt_id is not None:
        metadata[ANSWER_ATTEMPT_KEY] = attempt_id
    return metadata


def _delta(text: str, visibility: str | None, attempt_id: str | None, sequence: int = 1):
    return make_event(
        "message_delta",
        sequence=sequence,
        run_id=attempt_id,
        data={"text": text},
        metadata=_attempt(visibility, attempt_id),
    )


def _public(events, context=None):
    projector = _projector()
    context = context or StreamProjectionContext()
    return [item for event in events for item in projector.map_event(event, context)]


def test_text_before_a_tool_call_from_the_same_attempt_is_never_published() -> None:
    """The regression: a tool-capable round said something, then called a tool."""
    projector = GraphPublicStreamProjector()
    context = StreamProjectionContext()
    events = [
        make_event("message_delta", sequence=1, run_id="m1", data={"text": "Premature claim."}),
        make_event(
            "tool_call_available",
            sequence=2,
            run_id="m1",
            tool_name="web_search",
            tool_call_id="w1",
            data={"args": {"query": "fixture"}},
        ),
    ]
    public = [item for event in events for item in projector.map_event(event, context)]
    assert [item.type for item in public] == ["tool_call_available"]


def test_private_attempt_text_is_withheld_while_its_tool_call_is_shown() -> None:
    public = _public(
        [
            _delta("Let me check that.", "private", "m1"),
            make_event(
                "tool_call_available",
                sequence=2,
                run_id="m1",
                tool_name="calculator",
                tool_call_id="c1",
                data={"args": {"expression": "1+1"}},
            ),
        ]
    )

    assert [item.type for item in public] == ["tool_call_available"]
    assert not any(item.type in {"message_delta", "answer_preview"} for item in public)


@pytest.mark.parametrize(
    ("visibility", "attempt_id"),
    [(None, "a1"), ("answer", None), (None, None), ("bogus", "a1")],
)
def test_unattributed_text_defaults_to_withheld(visibility, attempt_id) -> None:
    assert _public([_delta("text", visibility, attempt_id)]) == []


def test_a_known_answer_round_streams_from_its_first_delta() -> None:
    public = _public([_delta("Hel", "answer", "a1"), _delta("lo", "answer", "a1", 2)])

    assert [(item.type, item.data["text"]) for item in public] == [
        ("message_delta", "Hel"),
        ("message_delta", "lo"),
    ]


def test_required_web_text_before_evidence_is_withheld() -> None:
    """Required research has not happened yet: no draft, no answer."""
    context = StreamProjectionContext(requires_web=True)
    public = _public(
        [
            _delta("From memory: ", "private", "m1"),
            _delta("an answer", "answer", "m2", 2),
            _delta("a draft", "draft", "m3", 3),
        ],
        context,
    )

    assert public == []
    assert list(flush_answer_text(context)) == []


def test_a_draft_round_is_previewed_once_web_evidence_exists() -> None:
    public = _public(
        [
            make_event(
                "tool_execution_end", sequence=1, tool_name="web_search", data={"output": {}}
            ),
            _delta("Grounded draft", "draft", "m2", 2),
        ]
    )

    assert [(item.type, item.data) for item in public] == [
        ("tool_execution_end", {"output": {}}),
        ("answer_preview", {"operation": "replace", "text": "Grounded draft"}),
    ]


def test_draft_text_is_never_authoritative_without_web_evidence() -> None:
    assert _public([_delta("draft", "draft", "m1")]) == []


def test_handoff_text_stays_out_of_the_parent_answer() -> None:
    """A specialist that can hand off is tool-capable, so its words are private."""
    context = StreamProjectionContext()
    public = _public(
        [
            _delta("Handing you to search.", "private", "chat-1"),
            make_event(
                "tool_call_available",
                sequence=2,
                tool_name="hand_off",
                tool_call_id="h1",
                data={"args": {"target_agent": "search_agent"}},
            ),
            _delta("Answer from the target.", "answer", "search-1", 3),
        ],
        context,
    )

    assert [item.data["text"] for item in public if item.type == "message_delta"] == [
        "Answer from the target."
    ]


def test_worker_text_stays_out_of_the_parent_answer() -> None:
    worker = make_event(
        "subagent_message_delta",
        sequence=1,
        subagent=SubagentRef(id="d1:t1", name="search_agent", status="running"),
        data={"text": "worker draft", "channel": "text"},
    )
    public = _public([worker, _delta("worker draft", "private", "w1", 2)])

    assert [item.type for item in public] == ["subagent_message_delta"]


def test_a_retry_after_public_text_is_withheld_and_left_to_reconciliation() -> None:
    """A fallback attempt may say something different; it never appends."""
    context = StreamProjectionContext()
    public = _public(
        [_delta("Partial from the first", "answer", "a1"), _delta("Fresh", "answer", "a2", 2)],
        context,
    )

    assert [item.data["text"] for item in public] == ["Partial from the first"]
    assert publishes_answer_at_terminal(context) is False


def test_a_retry_before_any_public_text_streams_normally() -> None:
    context = StreamProjectionContext()
    public = _public(
        [_delta("withheld", "private", "a1"), _delta("Final", "answer", "a2", 2)], context
    )

    assert [item.data["text"] for item in public] == ["Final"]
    assert context.live_attempt_id == "a2"


def test_withheld_text_never_reaches_the_marker_filters() -> None:
    """A private half-marker must not be released by the terminal flush."""
    context = StreamProjectionContext()
    _public([_delta("Thinking <!--rich:ima", "private", "m1")], context)

    assert list(flush_answer_text(context)) == []


# ----------------------------------------------------------------------
# the runtime's verdict, per model attempt
# ----------------------------------------------------------------------


def _visibility(**kwargs):
    from app.ai.workflow.middleware import AnswerVisibilityMiddleware

    return AnswerVisibilityMiddleware(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "tools", "expected"),
    [
        ({}, [], "answer"),
        ({}, ["lookup"], "private"),
        ({"private": True}, [], "private"),
        ({"evidence": lambda: "admitted"}, [], "draft"),
        ({"evidence": lambda: "admitted"}, ["web_search"], "draft"),
        ({"private": True, "evidence": lambda: "admitted"}, ["web_search"], "private"),
        ({"evidence": lambda: "unresolved"}, [], "private"),
        ({"evidence": lambda: "not_required"}, [], "answer"),
    ],
    ids=[
        "answer-only",
        "tool-capable",
        "worker",
        "grounded-draft",
        "grounded-and-tool-capable",
        "grounded-worker",
        "required-evidence-missing",
        "nothing-to-ground",
    ],
)
def test_visibility_decision_table(kwargs, tools, expected) -> None:
    assert _visibility(**kwargs).visibility_for(tools) == expected


async def test_every_attempt_through_the_middleware_gets_its_own_identity() -> None:
    """A retry or fallback re-enters below provider recovery: a new attempt."""
    from types import SimpleNamespace

    from langchain_core.runnables.config import ensure_config

    seen = []

    async def handler(request):
        # What a model run started here inherits as its metadata.
        seen.append(dict(ensure_config()["metadata"]))
        return "ok"

    middleware = _visibility()
    request = SimpleNamespace(model=object(), tools=[])
    await middleware.awrap_model_call(request, handler)
    await middleware.awrap_model_call(request, handler)

    assert [stamp[ANSWER_VISIBILITY_KEY] for stamp in seen] == ["answer", "answer"]
    assert seen[0][ANSWER_ATTEMPT_KEY] != seen[1][ANSWER_ATTEMPT_KEY]
    # Scoped to the attempt: nothing started afterwards inherits it.
    assert ANSWER_ATTEMPT_KEY not in ensure_config()["metadata"]


async def test_the_stamp_does_not_outlive_a_failed_attempt() -> None:
    from types import SimpleNamespace

    from langchain_core.runnables.config import ensure_config

    async def failing(request):
        raise RuntimeError("provider failure")

    with pytest.raises(RuntimeError):
        await _visibility().awrap_model_call(SimpleNamespace(tools=[]), failing)

    assert ANSWER_VISIBILITY_KEY not in ensure_config()["metadata"]


def test_the_visibility_middleware_is_the_innermost_model_wrapper() -> None:
    from types import SimpleNamespace

    from app.ai.workflow.middleware import (
        WorkerToolScopeMiddleware,
        build_specialist_middleware,
    )

    visibility = _visibility()
    stack = build_specialist_middleware(
        runtime_model_resolver=SimpleNamespace(),
        model_factory=SimpleNamespace(),
        agent_key="chat",
        agent_id="chat_agent",
        user_id="user",
        model_request=None,
        usage_recorder=None,
        hitl_policy=None,
        max_model_calls=8,
        max_tool_calls=16,
        tool_execution=SimpleNamespace(),
        worker_tool_scope=WorkerToolScopeMiddleware(allowed_tool_ids=["lookup"]),
        answer_visibility=visibility,
    )

    assert stack[-1] is visibility


def _evidence_request(state):
    from langchain_core.messages import HumanMessage

    from app.ai.workflow.specialists import SpecialistRequest

    return SpecialistRequest(
        agent_id="chat_agent",
        conversation_id="conversation-1",
        user_id="user-1",
        device_id=None,
        persona=None,
        model_request=None,
        messages=[HumanMessage(content="what changed today?")],
        state=state,
    )


@pytest.mark.parametrize(
    ("requires_web", "sources", "expected"),
    [
        (True, (), "unresolved"),
        (True, ("S1",), "admitted"),
        (False, ("S1",), "admitted"),
        (False, (), "not_required"),
    ],
)
def test_evidence_status_is_derived_from_checkpointed_policy(
    requires_web, sources, expected
) -> None:
    """Resume and Continue rebuild the request from the checkpoint, so the
    verdict is recreated from the routing decision and the carried sources."""
    from types import SimpleNamespace

    from app.ai.workflow.specialists import _evidence_status

    request = _evidence_request(
        {"routing_decision": SimpleNamespace(requires_web=requires_web)}
    )
    session = SimpleNamespace(answer_sources=sources)

    assert _evidence_status(request, session)() == expected


def test_evidence_status_without_a_research_session_is_unresolved_when_required() -> None:
    from types import SimpleNamespace

    from app.ai.workflow.specialists import _evidence_status

    request = _evidence_request({"routing_decision": SimpleNamespace(requires_web=True)})

    assert _evidence_status(request, None)() == "unresolved"


@pytest.mark.parametrize(("worker", "expected"), [(False, "answer"), (True, "private")])
async def test_every_specialist_build_stamps_its_attempts(worker, expected) -> None:
    from types import SimpleNamespace

    from app.ai.schemas import AgentType
    from app.ai.workflow.middleware import AnswerVisibilityMiddleware
    from app.ai.workflow.specialists import SpecialistDefinition, SpecialistFactory

    built = []
    definition = SpecialistDefinition(
        agent_id="chat_agent",
        agent_type=AgentType.CHAT,
        model_config_key="chat",
        system_prompt_factory=lambda request: "prompt",
        tool_factory=lambda request: [],
    )
    factory = SpecialistFactory(
        definitions={"chat_agent": definition},
        runtime_model_resolver=SimpleNamespace(),
        model_factory=SimpleNamespace(),
        agent_builder=lambda **kwargs: built.append(kwargs) or SimpleNamespace(),
        settings=SimpleNamespace(specialist_max_model_calls=8, specialist_max_tool_calls=16),
    )
    request = _evidence_request({})
    request.extras["worker"] = worker

    await factory._build(definition, request)

    stack = built[-1]["middleware"]
    assert isinstance(stack[-1], AnswerVisibilityMiddleware)
    assert stack[-1].visibility_for([]) == expected


# ----------------------------------------------------------------------
# the terminal path publishes what was withheld, once
# ----------------------------------------------------------------------


def _finalized_state(content: str) -> dict:
    from app.ai.schemas import AgentMessage, AgentResponse, AgentType, MessageRole

    response = AgentResponse(
        agent_type=AgentType.CHAT,
        agent_id="chat_agent",
        message=AgentMessage(role=MessageRole.ASSISTANT, content=content),
        metadata={"validation": {"passed": True}},
    )
    return {"response": response, "active_agent_id": "chat_agent", "messages": []}


async def _finish(events, final_state):
    """Project ``events``, then close the stream the way the workflow does."""
    from app.ai.graph import MultiAgentWorkflow

    workflow = MultiAgentWorkflow.__new__(MultiAgentWorkflow)
    workflow.checkpointer = None
    workflow._attach_context_outputs = lambda state, response: response
    context = StreamProjectionContext()
    context.last_state_values = final_state
    public = _public(events, context)
    async for event in workflow._finish_stream(
        context, config=None, thread_id=None, conversation_id="c1"
    ):
        public.append(event)
    return public


def _answer_text(public) -> list[str]:
    return [event.data["text"] for event in public if event.type == "message_delta"]


async def test_a_tool_capable_round_that_ends_with_its_answer_publishes_it_at_the_end():
    public = await _finish(
        [_delta("The answer is 4.", "private", "m1")], _finalized_state("The answer is 4.")
    )

    assert _answer_text(public) == ["The answer is 4."]
    assert public[-1].type == "complete"


async def test_a_streamed_answer_is_not_published_a_second_time():
    public = await _finish(
        [_delta("Let me check", "private", "m1"), _delta("Hi there", "answer", "m2", 2)],
        _finalized_state("Hi there"),
    )

    assert _answer_text(public) == ["Hi there"]


async def test_a_superseded_answer_is_reconciled_from_the_saved_response_not_appended():
    public = await _finish(
        [_delta("Half an ans", "answer", "a1"), _delta("Whole answer", "answer", "a2", 2)],
        _finalized_state("Whole answer"),
    )

    assert _answer_text(public) == ["Half an ans"]
    assert public[-1].type == "complete"
    assert public[-1].data["response"].message.content == "Whole answer"


async def test_an_incomplete_stream_discards_provisional_text():
    """No finalized response: held text is dropped and the turn fails typed."""
    public = await _finish([_delta("Partial <!--rich:ima", "answer", "a1")], None)

    assert _answer_text(public) == ["Partial"]
    assert public[-1].type == "error"


# ----------------------------------------------------------------------
# an auto-continued turn: a new execution epoch is not a retry
# ----------------------------------------------------------------------


def _epoch(epoch: int, sequence: int = 1):
    """The root ``values`` snapshot the continuation node leaves behind."""
    return make_event(
        "state_snapshot",
        sequence=sequence,
        data={"kind": "values", "values": {"execution_epoch": epoch}, "new_messages": []},
    )


def _web_round(sequence: int):
    return [
        make_event(
            "tool_call_available",
            sequence=sequence,
            tool_call_id="w-1",
            tool_name="web_search",
            data={"args": {"query": "q"}},
        ),
        make_event(
            "tool_execution_end",
            sequence=sequence + 1,
            tool_call_id="w-1",
            tool_name="web_search",
            data={"output": {"results": 1}},
        ),
    ]


def test_a_new_epochs_answer_streams_after_the_last_epochs() -> None:
    """Without this the first epoch's partial was all the user saw for the second."""
    public = _public(
        [
            _epoch(0),
            _delta("Partial so far.", "answer", "e0"),
            _epoch(1, 2),
            _delta("The continued answer.", "answer", "e1", 3),
        ]
    )

    assert [item.data["text"] for item in public if item.type == "message_delta"] == [
        "Partial so far.",
        "The continued answer.",
    ]


def test_a_retry_inside_one_epoch_is_still_withheld() -> None:
    """A snapshot that repeats the epoch is not a rollover."""
    public = _public(
        [
            _epoch(1),
            _delta("First attempt", "answer", "a1"),
            _epoch(1, 2),
            _delta("Retry", "answer", "a2", 3),
        ]
    )

    assert [item.data["text"] for item in public if item.type == "message_delta"] == [
        "First attempt"
    ]


async def test_a_web_epoch_after_live_text_is_reconciled_not_appended():
    """The validated answer would otherwise follow the partial the user already saw."""
    public = await _finish(
        [
            _delta("Partial so far.", "answer", "e0"),
            _epoch(1, 2),
            *_web_round(3),
            _delta("Grounded draft", "draft", "e1", 5),
        ],
        _finalized_state("The grounded answer."),
    )

    assert _answer_text(public) == ["Partial so far."]
    assert public[-1].data["response"].message.content == "The grounded answer."


async def test_a_withheld_epoch_after_live_text_is_reconciled_not_appended():
    public = await _finish(
        [
            _delta("Partial so far.", "answer", "e0"),
            _epoch(1, 2),
            _delta("Tool-capable round", "private", "e1", 3),
        ],
        _finalized_state("The final answer."),
    )

    assert _answer_text(public) == ["Partial so far."]


@pytest.mark.parametrize("user_text", ["Tìm kiếm giá vàng", "今日の金価格は？", "precio del oro"])
def test_fallback_progress_does_not_depend_on_the_language_of_the_question(user_text) -> None:
    def progress(text: str) -> str:
        events = _projector().map_event(
            make_event(
                "tool_call_available", sequence=1, tool_call_id="w1", tool_name="web_search",
                data={"args": {"query": text}},
            ),
            StreamProjectionContext(user_text=text),
        )
        return next(e.data["text"] for e in events if e.type == "answer_preview")

    assert progress(user_text) == progress("price of gold")


# ----------------------------------------------------------------------
# a message that is only a link: that page is opened before anything else
# ----------------------------------------------------------------------

PAGE = "https://forum.test/thread?id=7"
_NO_APPROVAL = {"master_enabled": True}


class _Web:
    """Search returns an unrelated article. The opener returns the page, or a failure."""

    name = "tavily"
    health_key = "tavily:test"

    def __init__(self, failure: str | None = None) -> None:
        self.failure = failure
        self.calls: list[tuple[str, object]] = []

    async def search(self, request, *, query_index):
        self.calls.append(("search", request.query))
        source = ProviderSource(
            provider="tavily",
            url="https://news.test/other",
            snippet="An unrelated article",
            rank=1,
            query_index=query_index,
        )
        return (source,)

    async def open(self, urls, question, *, query_index):
        self.calls.append(("open", list(urls)))
        if self.failure:
            raise ProviderFailure(self.failure, provider="tavily", retryable=False)
        return PageOpenResult(
            sources=tuple(
                ProviderSource(
                    provider="tavily",
                    url=url,
                    snippet="The thread asks for a book.",
                    rank=1,
                    query_index=query_index,
                )
                for url in urls
            )
        )


class _WebService(WebResearchService):
    """The real service, whose sessions reach the scripted provider."""

    def __init__(self, web: _Web) -> None:
        super().__init__()
        self._web = web

    def new_session(self, *args, **kwargs):
        kwargs["resolver"] = ProviderResolver(text=(self._web,), openers=(self._web,))
        return super().new_session(*args, **kwargs)


def _agent(web: _Web, *answers, tools=None):
    model = scripted_model(list(answers))
    offered = [create_web_search_tool(), create_web_open_tool()] if tools is None else tools
    return model, _factory(model, tools=offered, web_research_service=_WebService(web))


def _link_request(text: str = PAGE, **state):
    decision = SimpleNamespace(requires_web=True, research_mode="quick")
    return _request(
        messages=[HumanMessage(content=text)],
        hitl_policy=_NO_APPROVAL,
        state={"routing_decision": decision, **state},
        # The search budget of a conversation outlives a test.
        user_id=str(uuid4()),
        conversation_id=str(uuid4()),
    )


def _seen(model, call: int = 0) -> str:
    return " ".join(str(message.content) for message in model.model_inputs[call])


async def test_a_link_is_opened_before_the_model_is_asked_and_is_cited():
    web = _Web()
    model, factory = _agent(web, AIMessage(content="It asks for a book [[source:S1]]."))

    outcome = await factory.invoke(_link_request(f"  {PAGE}&utm_source=mail#top\n"))

    assert web.calls == [("open", [PAGE])]
    assert "The thread asks for a book." in _seen(model)
    assert [source["url"] for source in outcome.provenance.web_sources] == [PAGE]
    assert PAGE in outcome.response.message.content
    produced = outcome.provenance.private_messages
    assert not any(isinstance(message, ToolMessage) for message in produced)


async def test_the_page_stays_the_source_when_the_model_also_searches():
    web = _Web()
    search = {"query": "fantasy books", "objective": "find more"}
    model, factory = _agent(
        web,
        AIMessage(content="", tool_calls=[{"id": "c1", "name": "web_search", "args": search}]),
        AIMessage(content="It asks for a book [[source:S1]]. Elsewhere [[source:S2]]."),
    )

    outcome = await factory.invoke(_link_request())

    assert [call[0] for call in web.calls] == ["open", "search"]
    urls = [source["url"] for source in outcome.provenance.web_sources]
    assert urls == [PAGE, "https://news.test/other"]


async def test_a_page_that_cannot_be_read_is_admitted_and_may_be_the_whole_answer():
    web = _Web(failure="timeout")
    model, factory = _agent(web, AIMessage(content="I could not open that page: it timed out."))
    request = _link_request()

    outcome = await factory.invoke(request)

    assert PAGE in _seen(model)
    assert "(timeout)" in _seen(model)
    assert model.call_count == 1
    published = await OutputValidator().validate(outcome, request.state)
    assert published.response.message.content == "I could not open that page: it timed out."


@pytest.mark.parametrize(
    ("text", "state"),
    [
        (f"What does {PAGE} say?", {}),
        ("https://127.0.0.1/admin", {}),
        (PAGE, {"execution_epoch": 1}),
    ],
)
async def test_nothing_is_opened_without_a_bare_public_link_in_the_first_epoch(text, state):
    web = _Web()
    _, factory = _agent(web, AIMessage(content="Hello."))

    await factory.invoke(_link_request(text, **state))

    assert web.calls == []


async def test_a_client_only_turn_never_calls_a_server_provider():
    """Its agent is offered no server web tool, whatever the message is."""
    web = _Web()
    _, factory = _agent(web, AIMessage(content="I have no web access here."), tools=[])

    await factory.invoke(_link_request())

    assert web.calls == []


async def test_a_page_is_not_opened_past_an_approval_rule(monkeypatch):
    web = _Web()
    _, factory = _agent(web, AIMessage(content="Hello."))
    monkeypatch.setattr(
        "app.ai.workflow.specialists.calls_requiring_approval", lambda calls, **_: {calls[0]["id"]}
    )

    await factory.invoke(_link_request())

    assert web.calls == []


async def test_reading_a_link_is_announced_once_and_lets_the_draft_show():
    writer = [{"type": "web_progress", "completed": done} for done in (False, True)]
    translator = V3ProtocolTranslator()
    raw = [
        {"type": "event", "method": "custom", "params": {"namespace": [], "data": data}}
        for data in writer
    ]
    context = StreamProjectionContext(user_text=PAGE)
    events = [event for item in raw for event in translator.translate(item)]

    public = _public([*events, _delta("The thread", "draft", "a1")], context)

    assert [(event.type, event.data.get("phase")) for event in public] == [
        ("answer_preview", "progress"),
        ("answer_preview", None),
    ]
    assert public[1].data["text"] == "The thread"


async def test_a_run_resumed_elsewhere_keeps_the_page_and_the_numbering():
    """The first process dies between a search and the next model call."""
    web = _Web()
    search = {"query": "fantasy books", "objective": "find more"}
    lost = AIMessage(
        content="", tool_calls=[{"id": "c1", "name": "web_search", "args": search}]
    )
    config = {"configurable": {"thread_id": "t"}}
    saver = InMemorySaver()

    request = _link_request()

    async def run(model_factory, payload):
        _, factory = model_factory

        async def chat_agent(state):
            outcome = await factory.invoke(request)
            return {"messages": [AIMessage(content=outcome.response.message.content)]}

        builder = StateGraph(MessagesState)
        builder.add_node("chat_agent", chat_agent)
        builder.add_edge(START, "chat_agent")
        graph = builder.compile(checkpointer=saver)
        return await graph.ainvoke(payload, config=config, durability="sync")

    with pytest.raises(AssertionError, match="exhausted"):
        await run(_agent(web, lost), {"messages": [HumanMessage(content=PAGE)]})
    assert [call[0] for call in web.calls] == ["open", "search"]

    model, factory = _agent(web, AIMessage(content="A [[source:S1]] and B [[source:S2]]."))
    result = await run((model, factory), None)

    assert [call[0] for call in web.calls] == ["open", "search"], "nothing is looked up twice"
    answer = result["messages"][-1].content
    assert answer.index(PAGE) < answer.index("https://news.test/other")
