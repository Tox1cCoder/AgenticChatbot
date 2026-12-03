"""Only a node that answers the user may stream text to the user.

The router runs *inside* the graph now, so its model call streams like any
other — and its model returns a `RoutingDecision`. Users saw raw control-plane
JSON as the assistant's reply:

    {"agent_id":"chat_agent","confidence":1.0,"reason":"The user is providing
     a general greeting ('xin chào'), ..."}

The `internal` tag mechanism for this already existed and was already active
(`settings.suppress_internal_stream_chunks`, `_is_internal_run`). The router
just never set it. So the immediate cause was one missing annotation — and
relying on every future author to remember that annotation is what this module
refuses to do.

`planning_actions` had the same latent leak: it grades a plan with a second
model call and passes no config either, so the rubric's structured output would
interleave into a Planning answer.

Enforcement is therefore structural and fails closed: a delta attributed to a
node outside `SPECIALIST_NODE_NAMES` is not public, whether or not anyone
remembered to tag it -- not even when its run carries an answer-visibility
stamp. Inside a public node a second rule applies: only text from a model
attempt the runtime stamped ``answer`` (or ``draft``, for a grounded preview)
is published. An unstamped delta, attributed or not, is withheld; the terminal
path publishes the validated answer instead.
"""

from __future__ import annotations

import pytest

from app.services.event_streaming.events import ANSWER_ATTEMPT_KEY, ANSWER_VISIBILITY_KEY
from app.services.event_streaming.graph_public_projection import (
    GraphPublicStreamProjector,
    StreamProjectionContext,
)
from app.services.event_streaming.langchain_v3 import V3ProtocolTranslator

ROUTING_JSON = '{"agent_id":"chat_agent","confidence":1.0,"reason":"a general greeting"}'


#: The stamp ``AnswerVisibilityMiddleware`` puts on a trusted answer-only round.
ANSWER_STAMP = {ANSWER_VISIBILITY_KEY: "answer", ANSWER_ATTEMPT_KEY: "attempt-1"}


def _messages_event(
    text: str,
    *,
    node: str | None,
    namespace: list[str] | None = None,
    tags: list[str] | None = None,
    stamp: dict | None = ANSWER_STAMP,
) -> dict:
    """One v3 ``messages`` envelope carrying a text delta from ``node``.

    Stamped as an answer round by default, so the node rules below are shown
    to hold even for a run that claims to be an answer.
    """
    metadata: dict = dict(stamp or {})
    if node is not None:
        metadata["langgraph_node"] = node
    if tags is not None:
        metadata["tags"] = tags
    return {
        "type": "event",
        "method": "messages",
        "params": {
            "namespace": list(namespace or []),
            "data": (
                {
                    "event": "content-block-delta",
                    "delta": {"type": "text-delta", "text": text},
                },
                metadata,
            ),
        },
    }


def _public_text(events) -> str:
    projector = GraphPublicStreamProjector(
        tool_end_events_from_node_state=lambda *_args, **_kwargs: [],
    )
    ctx = StreamProjectionContext()
    translator = V3ProtocolTranslator()
    text = []
    for raw in events:
        for canonical in translator.translate(raw):
            for public in projector.map_event(canonical, ctx):
                if public.type in {"message_delta", "content_delta"}:
                    text.append((public.data or {}).get("text") or "")
    return "".join(text)


# ----------------------------------------------------------------------
# the reported symptom
# ----------------------------------------------------------------------


def test_the_routers_decision_never_reaches_the_user():
    """The exact string a user saw, from the node that produced it."""
    assert _public_text([_messages_event(ROUTING_JSON, node="route")]) == ""


def test_the_router_is_suppressed_even_when_nobody_tagged_it_internal():
    """Structural, not discipline-based. The tag is absent here on purpose."""
    event = _messages_event(ROUTING_JSON, node="route")
    assert "tags" not in event["params"]["data"][1]
    assert _public_text([event]) == ""


def test_the_plan_grader_output_never_reaches_the_user():
    """`planning_actions` grades a plan with a second model call."""
    rubric = '{"status":"needs_revision","evaluations":[{"criterion":"scope"}]}'
    assert _public_text([_messages_event(rubric, node="planning_actions")]) == ""


@pytest.mark.parametrize(
    "node",
    ["planning_dispatch", "planning_collect", "planning_package", "validate_output", "finalize"],
)
def test_no_other_control_plane_node_can_publish_text(node):
    assert _public_text([_messages_event("internal chatter", node=node)]) == ""


# ----------------------------------------------------------------------
# and the answer still gets through
# ----------------------------------------------------------------------


def test_every_specialist_node_still_streams_its_answer():
    """The failure mode of a too-narrow allowlist is a silent empty reply.

    Assert the whole allowlist, so adding a specialist without adding it here
    shows up as a failing test rather than as a user getting nothing.
    """
    from app.ai.workflow.graph_builder import SPECIALIST_NODE_NAMES

    for node in sorted(SPECIALIST_NODE_NAMES):
        assert _public_text([_messages_event("hello", node=node)]) == "hello", (
            f"{node} is an answer-producing node and must reach the user"
        )


def test_nested_specialist_model_output_streams_under_its_public_namespace():
    event = _messages_event(
        "hello",
        node="model",
        namespace=["search_agent:run-123"],
    )

    assert _public_text([event]) == "hello"


@pytest.mark.parametrize("namespace", [["route:run-1"], ["planning_actions:run-2"]])
def test_nested_internal_model_output_stays_private(namespace):
    assert _public_text(
        [_messages_event("internal", node="model", namespace=namespace)]
    ) == ""


# ----------------------------------------------------------------------
# a real compiled graph: the runtime's stamp survives both stream paths
# ----------------------------------------------------------------------


def _scripted_model(script: list[list]):
    """A deterministic streaming chat model that plays one turn per call.

    Each call plays the next entry of ``script``.
    """
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

    class StreamingModel(BaseChatModel):
        turns: list

        @property
        def _llm_type(self):
            return "streaming-test"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, **kwargs):
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=""))])

        async def _astream(self, messages, **kwargs):
            for chunk in self.turns.pop(0):
                yield ChatGenerationChunk(message=chunk)

    return StreamingModel(turns=script)


def _specialist_node(model, tools, *, evidence=None):
    """A public node that runs one specialist round in a real ``create_agent``
    subgraph with the visibility middleware."""
    from langchain.agents import create_agent

    from app.ai.workflow.middleware import AnswerVisibilityMiddleware

    agent = create_agent(
        model=model, tools=tools, middleware=[AnswerVisibilityMiddleware(evidence=evidence)]
    )

    async def run_agent(state, config):
        return await agent.ainvoke({"messages": state["messages"]}, config=config)

    return run_agent


async def _project_real_graph(model, tools, *, evidence=None):
    from langchain_core.messages import HumanMessage
    from langgraph.graph import END, START, MessagesState, StateGraph

    from app.services.event_streaming.langchain_v3 import iter_v3_events_from_graph

    builder = StateGraph(MessagesState)
    builder.add_node("search_agent", _specialist_node(model, tools, evidence=evidence))
    builder.add_edge(START, "search_agent")
    builder.add_edge("search_agent", END)
    graph = builder.compile()
    projector = GraphPublicStreamProjector(
        tool_end_events_from_node_state=lambda *_args, **_kwargs: [],
    )
    context = StreamProjectionContext()
    public = []
    async for event in iter_v3_events_from_graph(
        graph, {"messages": [HumanMessage(content="go")]}, config=None
    ):
        public.extend(projector.map_event(event, context))
    return public, context


async def test_a_real_answer_only_round_streams_each_model_chunk():
    from langchain_core.messages import AIMessageChunk

    model = _scripted_model([[AIMessageChunk(content=text, id="m1") for text in "ABC"]])

    public, context = await _project_real_graph(model, [])

    assert [e.data["text"] for e in public if e.type == "message_delta"] == ["A", "B", "C"]
    assert context.live_attempt_id


async def test_a_real_tool_capable_round_withholds_its_text_but_shows_its_tool():
    from langchain_core.messages import AIMessageChunk
    from langchain_core.tools import tool

    @tool
    def lookup(query: str) -> str:
        """Look something up."""
        return "found"

    call = {"name": "lookup", "args": '{"query": "x"}', "id": "call-1", "index": 0}
    model = _scripted_model(
        [
            [
                AIMessageChunk(content="Premature ", id="m1"),
                AIMessageChunk(content="claim.", id="m1"),
                AIMessageChunk(content="", id="m1", tool_call_chunks=[call], chunk_position="last"),
            ],
            [AIMessageChunk(content="Checked answer.", id="m2")],
        ]
    )

    public, context = await _project_real_graph(model, [lookup])

    assert not [e for e in public if e.type in {"message_delta", "answer_preview"}]
    assert [e.tool_call_id for e in public if e.type == "tool_call_available"] == ["call-1"]
    # Every round could call a tool, so the answer is left to the terminal path.
    assert context.answer_withheld is True
    assert context.live_attempt_id is None


def test_a_stamped_delta_without_a_node_is_published():
    """Scripted doubles emit no node; the runtime's stamp is what admits them."""
    assert _public_text([_messages_event("hello", node=None)]) == "hello"


@pytest.mark.parametrize("node", [None, "chat_agent"])
def test_an_unstamped_delta_is_withheld(node):
    """Missing visibility or attempt identity withholds live answer text."""
    assert _public_text([_messages_event("hello", node=node, stamp=None)]) == ""


def test_a_private_attempt_is_withheld():
    private = {ANSWER_VISIBILITY_KEY: "private", ANSWER_ATTEMPT_KEY: "attempt-1"}
    assert _public_text([_messages_event("hello", node="chat_agent", stamp=private)]) == ""


def test_the_allowlist_is_the_graphs_own_node_set_not_a_copy():
    """A hand-copied list would drift from the graph and silence a specialist."""
    from app.ai.workflow.graph_builder import (
        PLANNING_ENTRY_NODE,
        SPECIALIST_NODE_NAMES,
        SUBGRAPH_SPECIALIST_NODES,
    )
    from app.services.event_streaming.langchain_v3 import PUBLIC_ANSWER_NODES

    assert frozenset(SPECIALIST_NODE_NAMES) == PUBLIC_ANSWER_NODES
    assert set(SUBGRAPH_SPECIALIST_NODES) <= PUBLIC_ANSWER_NODES
    assert PLANNING_ENTRY_NODE in PUBLIC_ANSWER_NODES
    assert "route" not in PUBLIC_ANSWER_NODES


# ----------------------------------------------------------------------
# the annotation at the source, kept as well
# ----------------------------------------------------------------------


async def test_the_route_node_marks_its_model_run_internal():
    """Correct at the source too: the run is internal in traces, not just filtered."""
    from types import SimpleNamespace

    from app.ai.workflow.contracts import RoutingDecision
    from app.ai.workflow.graph_builder import make_route_node
    from app.ai.workflow.inventory import build_routing_inventory

    seen: dict = {}

    class _Router:
        context_builder = None

        async def route(self, context, inventory, **kwargs):
            seen.update(kwargs)
            return RoutingDecision(agent_id="chat_agent", confidence=1.0, reason="greeting")

    inventory = build_routing_inventory(base_agent_ids=["chat_agent"], custom_agents={})

    async def _build_routing_context(state, inv):
        return SimpleNamespace(message="xin chao", inventory_version=inv.version)

    runtime = SimpleNamespace(
        context=SimpleNamespace(
            routing_service=_Router(),
            inventory=inventory,
            build_routing_context=_build_routing_context,
        )
    )

    await make_route_node()({"turn_identity": None, "messages": []}, runtime=runtime)

    run_config = seen.get("run_config") or {}
    assert "internal" in (run_config.get("tags") or []), (
        f"the routing model run must be tagged internal; got {run_config!r}"
    )


async def test_a_real_grounded_round_with_tools_bound_is_previewed_as_a_draft():
    """After a search, the answering round keeps its tools and is still a draft."""
    from langchain_core.messages import AIMessageChunk
    from langchain_core.tools import tool

    @tool
    def web_search(query: str) -> str:
        """Search the web."""
        return "results"

    call = {"name": "web_search", "args": '{"query": "x"}', "id": "w1", "index": 0}
    model = _scripted_model(
        [
            [AIMessageChunk(content="", id="m1", tool_call_chunks=[call], chunk_position="last")],
            [AIMessageChunk(content=text, id="m2") for text in ("Grounded ", "draft")],
        ]
    )
    searched = {"done": False}

    def evidence():
        # Admitted once the search has run, as a research session reports it.
        if searched["done"]:
            return "admitted"
        searched["done"] = True
        return "not_required"

    public, _ = await _project_real_graph(model, [web_search], evidence=evidence)

    assert not [e for e in public if e.type == "message_delta"]
    previews = [e.data for e in public if e.type == "answer_preview"]
    assert previews == [
        {"operation": "replace", "text": "Grounded "},
        {"operation": "append", "text": "draft"},
    ]
