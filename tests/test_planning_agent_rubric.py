import json

import pytest
from langchain_core.messages import AIMessage

from app.ai.agents.planning_agent import PlanningAgent
from app.ai.schemas import AgentMessage, MessageRole, TodoStatus


def _agent():
    agent = PlanningAgent.__new__(PlanningAgent)
    agent.agent_config_key = "planning"
    agent.model_name = "test-model"
    agent.runtime_model_resolver = None
    agent.gemini_client = None
    agent.langchain_model = None
    agent.mcp_manager = None
    agent.tools = []
    agent._tools_generation_seen = 0
    return agent


class _FakeToolModel:
    def bind_tools(self, *_args, **_kwargs):
        return self


def _todo_call(description, todo_id="t1"):
    return {
        "id": "call-1",
        "name": "write_todos",
        "args": {
            "action": "set_todos",
            "todos": [
                {
                    "id": todo_id,
                    "description": description,
                    "status": TodoStatus.PENDING.value,
                    "order": 0,
                }
            ],
        },
    }


@pytest.mark.asyncio
async def test_generate_plan_attaches_satisfied_rubric_metadata(monkeypatch):
    agent = _agent()

    class _Runtime:
        provider = "gemini"
        model = "test-model"
        temperature = 0
        api_key = None
        key_source = "none"
        source = "default"
        warnings = []
        is_custom_model = False
        provider_fallback = None
        context_window = None
        fallback_config = None

    monkeypatch.setattr(
        agent, "_resolve_runtime_model_config", lambda *_args, **_kwargs: _Runtime()
    )
    monkeypatch.setattr(
        agent,
        "_create_langchain_model_from_runtime",
        lambda *_args, **_kwargs: (_FakeToolModel(), False),
    )

    responses = [
        AIMessage(content="", tool_calls=[_todo_call("Implement native planning rubric grading")]),
        AIMessage(
            content=(
                '{"rubric":"- request_fit: The tasks fit the user request.",'
                '"rationale":"Small feature plan."}'
            )
        ),
        AIMessage(
            content='{"result":"satisfied","explanation":"ok","criteria":[{"name":"request_fit","passed":true}]}'
        ),
    ]

    async def fake_invoke(_model, _messages, run_config=None):
        return responses.pop(0)

    monkeypatch.setattr(agent, "_ainvoke_with_retries", fake_invoke)

    response = await agent.generate_plan(
        AgentMessage(role=MessageRole.USER, content="Add rubric grading"),
        conversation_id="conv-1",
    )

    assert response.error is None
    assert (
        response.metadata["todos"][0]["description"] == "Implement native planning rubric grading"
    )
    assert response.metadata["planning_rubric"]["status"] == "satisfied"
    assert response.metadata["planning_rubric"]["iterations"] == 1


@pytest.mark.asyncio
async def test_generate_plan_revises_after_needs_revision(monkeypatch):
    agent = _agent()

    class _Runtime:
        provider = "gemini"
        model = "test-model"
        temperature = 0
        api_key = None
        key_source = "none"
        source = "default"
        warnings = []
        is_custom_model = False
        provider_fallback = None
        context_window = None
        fallback_config = None

    monkeypatch.setattr(
        agent, "_resolve_runtime_model_config", lambda *_args, **_kwargs: _Runtime()
    )
    monkeypatch.setattr(
        agent,
        "_create_langchain_model_from_runtime",
        lambda *_args, **_kwargs: (_FakeToolModel(), False),
    )

    responses = [
        AIMessage(content="", tool_calls=[_todo_call("Fix backend")]),
        AIMessage(
            content=(
                '{"rubric":"- concrete_backend_scope: Backend tasks name concrete '
                'behavior.","rationale":"The candidate is vague."}'
            )
        ),
        AIMessage(
            content=(
                '{"result":"needs_revision","explanation":"vague","criteria":['
                '{"name":"concrete_backend_scope","passed":false,"gap":'
                '"Name the concrete backend behavior."}]}'
            )
        ),
        AIMessage(
            content="",
            tool_calls=[_todo_call("Add native Planning rubric evaluator and metadata contract")],
        ),
        AIMessage(
            content='{"result":"satisfied","explanation":"ok","criteria":[{"name":"concrete_backend_scope","passed":true}]}'
        ),
    ]

    async def fake_invoke(_model, messages, run_config=None):
        if len(responses) == 2:
            assert "Name the concrete backend behavior" in str(messages[-1].content)
        return responses.pop(0)

    monkeypatch.setattr(agent, "_ainvoke_with_retries", fake_invoke)

    response = await agent.generate_plan(
        AgentMessage(role=MessageRole.USER, content="Add rubric grading"),
        conversation_id="conv-1",
    )

    assert response.error is None
    assert response.metadata["todos"][0]["description"] == (
        "Add native Planning rubric evaluator and metadata contract"
    )
    assert response.metadata["planning_rubric"]["status"] == "satisfied"
    assert response.metadata["planning_rubric"]["iterations"] == 2


@pytest.mark.asyncio
async def test_generate_plan_marks_max_iterations_reached(monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "planning_rubric_max_iterations", 1)
    agent = _agent()

    class _Runtime:
        provider = "gemini"
        model = "test-model"
        temperature = 0
        api_key = None
        key_source = "none"
        source = "default"
        warnings = []
        is_custom_model = False
        provider_fallback = None
        context_window = None
        fallback_config = None

    monkeypatch.setattr(
        agent, "_resolve_runtime_model_config", lambda *_args, **_kwargs: _Runtime()
    )
    monkeypatch.setattr(
        agent,
        "_create_langchain_model_from_runtime",
        lambda *_args, **_kwargs: (_FakeToolModel(), False),
    )

    responses = [
        AIMessage(content="", tool_calls=[_todo_call("Fix backend")]),
        AIMessage(
            content=(
                '{"rubric":"- concrete_scope: Tasks should name the concrete behavior '
                'for this request.","rationale":"The candidate is vague."}'
            )
        ),
        AIMessage(
            content=(
                '{"result":"needs_revision","explanation":"vague","criteria":['
                '{"name":"concrete_scope","passed":false,"gap":"Be concrete."}]}'
            )
        ),
    ]

    async def fake_invoke(_model, _messages, run_config=None):
        return responses.pop(0)

    monkeypatch.setattr(agent, "_ainvoke_with_retries", fake_invoke)

    response = await agent.generate_plan(
        AgentMessage(role=MessageRole.USER, content="Add rubric grading"),
        conversation_id="conv-1",
    )

    assert response.metadata["planning_rubric"]["status"] == "max_iterations_reached"
    assert response.metadata["planning_rubric"]["feedback"]


@pytest.mark.asyncio
async def test_generate_plan_marks_grader_error(monkeypatch):
    agent = _agent()

    class _Runtime:
        provider = "gemini"
        model = "test-model"
        temperature = 0
        api_key = None
        key_source = "none"
        source = "default"
        warnings = []
        is_custom_model = False
        provider_fallback = None
        context_window = None
        fallback_config = None

    monkeypatch.setattr(
        agent, "_resolve_runtime_model_config", lambda *_args, **_kwargs: _Runtime()
    )
    monkeypatch.setattr(
        agent,
        "_create_langchain_model_from_runtime",
        lambda *_args, **_kwargs: (_FakeToolModel(), False),
    )

    responses = [
        AIMessage(content="", tool_calls=[_todo_call("Implement native planning rubric grading")]),
        AIMessage(
            content=(
                '{"rubric":"- request_fit: Tasks fit this request.",'
                '"rationale":"Generated from context."}'
            )
        ),
        RuntimeError("grader unavailable"),
    ]

    async def fake_invoke(_model, _messages, run_config=None):
        value = responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(agent, "_ainvoke_with_retries", fake_invoke)

    response = await agent.generate_plan(
        AgentMessage(role=MessageRole.USER, content="Add rubric grading"),
        conversation_id="conv-1",
    )

    assert response.error is None
    assert response.metadata["planning_rubric"]["status"] == "grader_error"
    # The metadata is persisted and published, so it names the failure's type
    # and never carries the provider's own exception text.
    assert "RuntimeError" in response.metadata["planning_rubric"]["error"]
    assert "grader unavailable" not in json.dumps(response.metadata["planning_rubric"])


@pytest.mark.asyncio
async def test_graph_rubric_review_failure_names_the_type_not_the_text(monkeypatch):
    from types import SimpleNamespace

    from app.ai.graph import MultiAgentWorkflow

    async def _failing_review(**_kwargs):
        raise RuntimeError("upstream said https://internal.example/?key=secret")

    workflow = MultiAgentWorkflow.__new__(MultiAgentWorkflow)
    workflow.planning_agent = SimpleNamespace(review_todos_with_planning_rubric=_failing_review)
    monkeypatch.setattr(workflow, "_latest_user_text", lambda _state: "plan it")

    attempt = await workflow._review_planning_todos_with_rubric(
        state={"context": {}, "messages": []},
        todos=[{"id": "t1", "description": "x", "status": "pending"}],
    )

    metadata = attempt.metadata()
    assert metadata["status"] == "grader_error"
    assert "RuntimeError" in metadata["error"]
    assert "internal.example" not in json.dumps(metadata)


@pytest.mark.asyncio
async def test_rubric_calls_send_the_request_and_tasks_as_a_human_turn(monkeypatch):
    """A lone system message has no contents; Gemini rejects it outright."""
    from langchain_core.messages import HumanMessage, SystemMessage

    agent = _agent()
    sent: list[list] = []

    async def _record(_llm, messages, **_kwargs):
        sent.append(list(messages))
        return AIMessage(content='{"rubric": "- fit: tasks fit.", "rationale": "ok"}')

    monkeypatch.setattr(agent, "_ainvoke_with_retries", _record)
    todos = [{"id": "t1", "description": "Pack snacks", "status": "pending", "order": 0}]

    await agent._resolve_planning_rubric_contract(
        llm=object(),
        caller_rubric=None,
        user_message="Plan a 60-minute park outing",
        candidate_todos=todos,
        existing_todos=None,
        plan_modified=False,
    )
    await agent._grade_planning_todos(
        llm=object(),
        rubric="- fit: tasks fit.",
        user_message="Plan a 60-minute park outing",
        candidate_todos=todos,
        existing_todos=None,
        plan_modified=False,
        iteration=1,
    )

    assert len(sent) == 2
    for messages in sent:
        assert [type(message) for message in messages] == [SystemMessage, HumanMessage]
        human = json.loads(messages[1].content)
        assert human["user_message"] == "Plan a 60-minute park outing"
        assert human["candidate_todos"][0]["description"] == "Pack snacks"
        assert "Pack snacks" not in messages[0].content


class _StructuredGraderModel:
    """A grader model that honours ``with_structured_output`` like the real adapters."""

    def __init__(self, result):
        self._result = result
        self.bound = []

    def with_structured_output(self, schema, *, include_raw=False):
        self.bound.append((schema, include_raw))
        outer = self

        class _Bound:
            async def ainvoke(self, _messages, *_args, **_kwargs):
                return outer._result

        return _Bound()


async def _grade(agent, llm):
    agent.recorder = None  # no usage ledger in these tests
    return await agent._grade_planning_todos(
        llm=llm,
        rubric="- request_fit: The tasks fit the request.",
        user_message="Plan a team outing",
        candidate_todos=[{"id": "t1", "description": "Book a venue", "status": "pending"}],
        existing_todos=None,
        plan_modified=False,
        iteration=2,
    )


@pytest.mark.asyncio
async def test_the_grader_is_bound_to_the_grade_schema():
    from app.ai.planning_rubric import PlanningRubricCriterionResult, PlanningRubricGrade

    grade = PlanningRubricGrade(
        result="needs_revision",
        explanation="Missing a budget.",
        criteria=[PlanningRubricCriterionResult(name="budget", passed=False, gap="No budget")],
    )
    llm = _StructuredGraderModel({"raw": AIMessage(content=""), "parsed": grade})

    evaluation = await _grade(_agent(), llm)

    assert llm.bound == [(PlanningRubricGrade, True)]
    assert evaluation.iteration == 2
    assert evaluation.result == "needs_revision"
    assert [(c.name, c.passed, c.gap) for c in evaluation.criteria] == [
        ("budget", False, "No budget")
    ]


@pytest.mark.asyncio
async def test_an_unparsed_structured_reply_falls_back_to_its_json_text():
    raw = AIMessage(
        content=json.dumps(
            {
                "result": "satisfied",
                "explanation": "Fits.",
                "criteria": [{"name": "request_fit", "passed": True}],
            }
        )
    )
    llm = _StructuredGraderModel({"raw": raw, "parsed": None, "parsing_error": "x"})

    evaluation = await _grade(_agent(), llm)

    assert evaluation.result == "satisfied"
    assert evaluation.criteria[0].name == "request_fit"


@pytest.mark.asyncio
async def test_a_sentence_for_criteria_is_still_a_grader_error_not_a_crash():
    """The retest's failure: free JSON with ``criteria`` as a string."""
    raw = AIMessage(
        content='{"result": "satisfied", "explanation": "ok", "criteria": "All criteria met."}'
    )
    llm = _StructuredGraderModel({"raw": raw, "parsed": None, "parsing_error": "x"})

    evaluation = await _grade(_agent(), llm)

    assert evaluation.result == "grader_error"
    assert evaluation.iteration == 2
    # Persisted with the plan: the model's text stays out of it.
    assert "All criteria met" not in evaluation.explanation
    assert evaluation.explanation.endswith("(ValidationError).")


def test_the_grade_schema_cannot_claim_a_grader_error():
    from pydantic import ValidationError

    from app.ai.planning_rubric import PlanningRubricGrade

    with pytest.raises(ValidationError):
        PlanningRubricGrade(result="grader_error")
