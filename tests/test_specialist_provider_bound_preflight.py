"""The budget preflight counts the request the provider actually receives.

Each case drives a real ``create_agent`` subgraph through the assembled
specialist stack and compares two observations of the same model round: the
tool list the token preflight counted and the tool list bound for the provider.
The preflight is the production ``BaseAgent._preflight_model_request`` bound to
a probe, so the counting and the hard-limit refusal are the real ones.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from app.ai.agents.base_agent import BaseAgent
from app.ai.request_budget import ContextBudgetExceededError
from app.ai.schemas import AgentType
from app.ai.workflow.specialists import SpecialistDefinition, SpecialistFactory
from tests.test_specialist_subgraph_execution import (
    _request,
    disable_langsmith_tracing,  # noqa: F401 - fixture used through usefixtures
    scripted_model,
)

pytestmark = pytest.mark.usefixtures("disable_langsmith_tracing")

#: Big enough that the input budget is real, small enough that one heavy
#: tool schema crosses its hard ratio on its own.
_SMALL_WINDOW = {"max_input_tokens": 24_000}
_LARGE_WINDOW = {"max_input_tokens": 400_000}
#: Roughly 30k tokens of description: over the small window, under the large.
_HEAVY_DESCRIPTION = "Returns a detailed record. " * 4_500


class PreflightProbe:
    """Runs the production preflight and remembers what it counted."""

    def __init__(self) -> None:
        self.counted: list[dict] = []
        self.visibility: list[str | None] = []

    def _build_compaction_callbacks(self, conversation_id, user_id):
        return None, None

    async def _preflight_model_request(self, runtime_config, **kwargs):
        from langchain_core.runnables.config import ensure_config

        # What a config-less model call made from inside the preflight -- the
        # emergency summariser's -- would inherit.
        self.visibility.append(ensure_config().get("metadata", {}).get("answer_visibility"))
        tools = list(kwargs.get("tools") or ())
        self.counted.append(
            {
                "provider": runtime_config.provider,
                "tools": sorted(_tool_name(item) for item in tools),
                "schemas": [_schema(item) for item in sorted(tools, key=_tool_name)],
            }
        )
        return await BaseAgent._preflight_model_request(self, runtime_config, **kwargs)


def _tool_name(item) -> str:
    return str(getattr(item, "name", None) or (item or {}).get("name") or "")


def _schema(item) -> dict:
    return {
        "name": _tool_name(item),
        "description": getattr(item, "description", ""),
        "parameters": item.get_input_schema().model_json_schema(),
    }


def _config(provider: str, context_window: dict, fallback=None) -> SimpleNamespace:
    return SimpleNamespace(
        agent_key="chat",
        provider=provider,
        model=f"{provider}-model",
        temperature=1.0,
        api_key="key",
        key_source="user",
        source="default",
        warnings=[],
        capabilities={},
        reasoning_effort=None,
        fallback_config=fallback,
        context_window=dict(context_window),
    )


def _resolver(config: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(resolve_runtime_config=lambda *a, **k: config)


def _factory(model, catalog: list, probe: PreflightProbe, *, config=None, settings=None):
    definition = SpecialistDefinition(
        agent_id="chat_agent",
        agent_type=AgentType.CHAT,
        model_config_key="chat",
        system_prompt_factory=lambda request: "You are a helpful assistant.",
        tool_factory=lambda request: list(catalog),
        output_policy_ids=("public_content",),
        agent=probe,
    )
    return SpecialistFactory(
        definitions={"chat_agent": definition},
        runtime_model_resolver=_resolver(config or _config("openai", _LARGE_WINDOW)),
        model_factory=SimpleNamespace(create_model_from_runtime=lambda config, **kw: model),
        usage_recorder=None,
        settings=settings
        or SimpleNamespace(
            generation_hard_model_calls_per_epoch=6,
            generation_soft_model_calls_per_epoch=5,
            generation_hard_tool_calls_per_epoch=6,
            generation_soft_tool_calls_per_epoch=5,
        ),
    )


def _spy_provider_offers(model, monkeypatch) -> list[list[str]]:
    """The tool names bound for each provider call, ``[]`` for a tool-free call.

    ``create_agent`` calls ``bind`` rather than ``bind_tools`` when the request
    carries no tools, so both are recorded.
    """
    offers: list[list[str]] = []
    bind_tools = type(model).bind_tools

    def spy_bind_tools(self, tools, **kwargs):
        offers.append(sorted(_tool_name(item) for item in tools))
        return bind_tools(self, tools, **kwargs)

    def spy_bind(self, **kwargs):
        offers.append([])
        return self

    monkeypatch.setattr(type(model), "bind_tools", spy_bind_tools)
    monkeypatch.setattr(type(model), "bind", spy_bind, raising=False)
    return offers


def _call(name: str, call_id: str, **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def _catalog_with_search(loaded_tool):
    catalog: list = []

    @tool
    def tool_search(query: str) -> str:
        """Find and load a tool for the current request."""
        if loaded_tool not in catalog:
            catalog.append(loaded_tool)
        return f"loaded {loaded_tool.name}"

    catalog.append(tool_search)
    return catalog


@tool
def fetch_record(record_id: str) -> str:
    """Fetch one record by identifier."""
    return f"record {record_id}"


async def test_a_tool_loaded_mid_turn_is_counted_with_the_request_that_offers_it(monkeypatch):
    probe = PreflightProbe()
    model = scripted_model(
        [_call("tool_search", "c1", query="records"), AIMessage(content="done")]
    )
    offers = _spy_provider_offers(model, monkeypatch)

    outcome = await _factory(model, _catalog_with_search(fetch_record), probe).invoke(_request())

    assert outcome.response.message.content == "done"
    assert [entry["tools"] for entry in probe.counted] == offers
    assert offers == [["tool_search"], ["fetch_record", "tool_search"]]
    loaded_schema = probe.counted[1]["schemas"][0]
    assert loaded_schema == _schema(fetch_record)


async def test_an_oversized_tool_loaded_mid_turn_never_reaches_the_provider(monkeypatch):
    @tool(description=_HEAVY_DESCRIPTION)
    def heavy_report(report_id: str) -> str:
        return report_id

    probe = PreflightProbe()
    model = scripted_model(
        [_call("tool_search", "c1", query="reports"), AIMessage(content="never sent")]
    )
    offers = _spy_provider_offers(model, monkeypatch)
    factory = _factory(
        model,
        _catalog_with_search(heavy_report),
        probe,
        config=_config("openai", _SMALL_WINDOW),
    )

    with pytest.raises(ContextBudgetExceededError) as raised:
        await factory.invoke(_request())

    assert raised.value.code == "context_budget_fixed_input_exceeded"
    assert model.call_count == 1
    assert offers == [["tool_search"]]
    assert probe.counted[-1]["tools"] == ["heavy_report", "tool_search"]


async def test_a_tool_that_expired_between_rounds_is_not_counted(monkeypatch):
    catalog = [fetch_record]

    @tool
    def short_lived(query: str) -> str:
        """A deferred tool whose binding expires after one use."""
        catalog.remove(short_lived)
        return "used"

    catalog.append(short_lived)
    probe = PreflightProbe()
    model = scripted_model([_call("short_lived", "c1", query="x"), AIMessage(content="ok")])
    offers = _spy_provider_offers(model, monkeypatch)

    await _factory(model, catalog, probe).invoke(_request())

    assert offers == [["fetch_record", "short_lived"], ["fetch_record"]]
    assert [entry["tools"] for entry in probe.counted] == offers


async def test_a_worker_allowlist_is_applied_before_counting(monkeypatch):
    @tool
    def forbidden_write(target: str) -> str:
        """Write to a target outside this worker's dispatch."""
        return target

    probe = PreflightProbe()
    model = scripted_model([AIMessage(content="worker answer")])
    offers = _spy_provider_offers(model, monkeypatch)

    await _factory(model, [fetch_record, forbidden_write], probe).invoke(
        _request(extras={"worker": True, "allowed_tool_ids": ["fetch_record"]})
    )

    assert offers == [["fetch_record"]]
    assert [entry["tools"] for entry in probe.counted] == offers


async def test_forced_synthesis_is_counted_tool_free(monkeypatch):
    probe = PreflightProbe()
    model = scripted_model(
        [
            _call("fetch_record", "c1", record_id="a"),
            _call("fetch_record", "c2", record_id="b"),
            AIMessage(content="final answer"),
        ]
    )
    offers = _spy_provider_offers(model, monkeypatch)
    settings = SimpleNamespace(
        generation_soft_tool_calls_per_epoch=1,
        generation_hard_tool_calls_per_epoch=3,
        generation_soft_model_calls_per_epoch=5,
        generation_hard_model_calls_per_epoch=6,
    )

    outcome = await _factory(model, [fetch_record], probe, settings=settings).invoke(_request())

    assert outcome.response.message.content == "final answer"
    assert offers == [["fetch_record"], ["fetch_record"], []]
    assert [entry["tools"] for entry in probe.counted] == offers


async def test_a_fallback_is_prepared_and_counted_against_its_own_window(monkeypatch):
    """The primary fails; the fallback has a window the loaded tool overflows."""

    @tool(description=_HEAVY_DESCRIPTION)
    def heavy_report(report_id: str) -> str:
        return report_id

    fallback = _config("anthropic", _SMALL_WINDOW)
    primary = _config("openai", _LARGE_WINDOW, fallback=fallback)
    probe = PreflightProbe()
    primary_model = scripted_model([_call("tool_search", "c1", query="reports")])
    fallback_model = scripted_model([AIMessage(content="never sent")])
    calls = {"primary": 0}

    class FailingSecondRound(type(primary_model)):
        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            calls["primary"] += 1
            if calls["primary"] > 1:
                raise RuntimeError("provider unavailable")
            return await super()._agenerate(messages, stop, run_manager, **kwargs)

    primary_model = FailingSecondRound(responses=list(primary_model.responses))
    offers = _spy_provider_offers(primary_model, monkeypatch)
    factory = _factory(primary_model, _catalog_with_search(heavy_report), probe, config=primary)
    factory._model_factory = SimpleNamespace(
        create_model_from_runtime=lambda config, **kw: (
            fallback_model if config.provider == "anthropic" else primary_model
        )
    )

    with pytest.raises(ContextBudgetExceededError):
        await factory.invoke(_request())

    assert [entry["provider"] for entry in probe.counted] == ["openai", "openai", "anthropic"]
    assert probe.counted[1]["tools"] == probe.counted[2]["tools"]
    assert probe.counted[2]["tools"] == ["heavy_report", "tool_search"]
    assert offers == [["tool_search"], ["heavy_report", "tool_search"]]
    assert fallback_model.call_count == 0


async def test_reply_only_counts_no_schemas_and_answers_on_its_first_call(monkeypatch):
    probe = PreflightProbe()
    model = scripted_model([AIMessage(content="Four.")])
    offers = _spy_provider_offers(model, monkeypatch)

    outcome = await _factory(model, [fetch_record], probe).invoke(
        _request(state={"response_mode": "answer_only"}, extras={"disable_tools": True})
    )

    assert outcome.response.message.content == "Four."
    assert model.call_count == 1
    assert offers == [[]]
    assert probe.counted == [{"provider": "openai", "tools": [], "schemas": []}]


async def test_work_inside_the_preflight_is_never_tagged_as_the_answer(monkeypatch):
    """A tool-free call is the public answer; the summariser it may run is not."""
    probe = PreflightProbe()
    model = scripted_model([AIMessage(content="Four.")])

    await _factory(model, [fetch_record], probe).invoke(
        _request(state={"response_mode": "answer_only"}, extras={"disable_tools": True})
    )

    assert probe.visibility == ["private"]
