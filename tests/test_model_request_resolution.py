"""Per-message model requests: one shape, one precedence, provider-owned defaults.

Reproduces the 2026-12-18 simulation: ROUTER_PROVIDER=openai with only Gemini
configured, and a nested ``modelConfig.all`` request, produced the router pair
``gemini:gpt-6-luna`` and a provider 404.
"""

from __future__ import annotations

from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.ai.agent_config import AGENT_CONFIG
from app.core.runtime_modeling import StrictRuntimeResolutionError, select_request_override
from app.schemas.message import MessageCreate
from app.services.model_config_service import ModelConfigService

USER_ID = uuid4()
LITE = {"provider": "gemini", "model": "gemini-3.5-flash-lite"}


def _snapshot(provider: str, models: list[str], *, configured: bool = True) -> dict:
    return {
        "provider_type": provider,
        "configured": configured,
        "key_source": "env" if provider == "gemini" else "db",
        "sync_status": "ready" if models else "never_synced",
        "models": [
            {"id": model_id, "provider_type": provider, "recommended": index == 0}
            for index, model_id in enumerate(models)
        ],
    }


def _service(snapshots: dict[str, dict], rows=()) -> ModelConfigService:
    repository = MagicMock()
    repository.get_all_by_user.return_value = list(rows)
    provider = MagicMock()
    provider.get_cached_provider_status.side_effect = lambda _uid, name: snapshots.get(
        name, {"configured": False, "models": []}
    )
    provider.resolve_provider_credentials.side_effect = lambda _uid, name: (
        {"api_key": "key", "key_source": snapshots[name]["key_source"]}
        if snapshots.get(name, {}).get("configured")
        else {"api_key": None, "key_source": "none"}
    )
    return ModelConfigService(repository, provider)


GEMINI_ONLY = {
    "gemini": _snapshot("gemini", ["gemini-3.5-flash-lite", "gemini-3-flash-preview"]),
    "openai": _snapshot("openai", [], configured=False),
}


@pytest.fixture
def router_pinned_to_openai(monkeypatch):
    monkeypatch.setitem(
        AGENT_CONFIG,
        "router",
        {"provider": "openai", "model": "gpt-6-luna", "temperature": 1.0},
    )


def _message(model_config) -> MessageCreate:
    return MessageCreate(conversation_id=uuid4(), content="hi", modelConfig=model_config)


# --------------------------------------------------------------------- schema


def test_flat_model_config_is_read_as_all():
    assert _message(LITE).model_config_field == {"all": LITE}


def test_nested_model_config_keeps_explicit_null_entries():
    request = _message({"all": LITE, "rag": None}).model_config_field
    assert request == {"all": LITE, "rag": None}


def test_camel_case_entry_fields_normalize_to_snake_case():
    request = _message({"chat": {"provider": "gemini", "reasoningEffort": "low"}})
    assert request.model_config_field == {"chat": {"provider": "gemini", "reasoning_effort": "low"}}


@pytest.mark.parametrize(
    "model_config",
    [
        {"provider": "gemini", "all": {"model": "x"}},
        {"provider": "anthropic", "model": "claude"},
        {"all": {"provider": "gemini", "modle": "typo"}},
        {"everyone": LITE},
        ["gemini"],
    ],
)
def test_malformed_model_config_is_rejected(model_config):
    with pytest.raises(ValidationError):
        _message(model_config)


# ------------------------------------------------------------------ precedence


def test_agent_entry_beats_all():
    request = {"all": LITE, "rag": {"model": "gemini-3-flash-preview"}}
    assert select_request_override(request, "rag") == {"model": "gemini-3-flash-preview"}
    assert select_request_override(request, "chat") == LITE


def test_null_agent_entry_skips_all():
    assert select_request_override({"all": LITE, "rag": None}, "rag") is None


def test_single_entry_is_returned_unchanged():
    custom = {"provider_type": "openai", "model": "gpt-4.1-mini"}
    assert select_request_override(custom, "custom") is custom


# ------------------------------------------------------------------ resolution


def test_nested_all_request_reaches_the_router_as_a_gemini_pair(router_pinned_to_openai):
    service = _service(GEMINI_ONLY)

    resolved = service.resolve_runtime_config(
        USER_ID,
        "router",
        {"all": LITE},
        require_capabilities=frozenset({"supports_structured_output"}),
        allow_provider_fallback=False,
    )

    assert (resolved.provider, resolved.model) == ("gemini", "gemini-3.5-flash-lite")


def test_pinned_unconfigured_router_never_pairs_gemini_with_an_openai_model(
    router_pinned_to_openai,
):
    service = _service(GEMINI_ONLY)

    lenient = service.resolve_runtime_config(USER_ID, "router")
    assert (lenient.provider, lenient.model) == ("gemini", "gemini-3.5-flash-lite")

    with pytest.raises(StrictRuntimeResolutionError) as raised:
        service.resolve_runtime_config(USER_ID, "router", allow_provider_fallback=False)
    assert raised.value.reason == "provider_fallback"


def test_entry_without_provider_keeps_the_resolved_provider():
    openai_only = {
        "gemini": _snapshot("gemini", [], configured=False),
        "openai": _snapshot("openai", ["gpt-5.6-sol"]),
    }
    service = _service(openai_only)

    resolved = service.resolve_runtime_config(USER_ID, "chat", {"all": {"temperature": 0.2}})

    assert resolved.provider == "openai"
    assert resolved.model == "gpt-5.6-sol"
    assert resolved.temperature == 0.2
    assert resolved.provider_fallback is None


def test_null_agent_entry_uses_the_saved_preference():
    row = MagicMock(
        agent_key="rag",
        provider_type="gemini",
        model="gemini-3-flash-preview",
        allow_custom_model=False,
        temperature=1.0,
        reasoning_effort=None,
    )
    service = _service(GEMINI_ONLY, rows=[row])

    resolved = service.resolve_runtime_config(USER_ID, "rag", {"all": LITE, "rag": None})

    assert resolved.model == "gemini-3-flash-preview"
    assert resolved.source == "persisted"


def test_unlisted_deployment_default_is_reported(monkeypatch):
    monkeypatch.setitem(AGENT_CONFIG, "rag", {"model": "gemini-3-pro-preview", "temperature": 1.0})
    service = _service(GEMINI_ONLY)

    rag = service.get_effective_model_config(USER_ID)["rag"]

    assert rag["model"] == "gemini-3-pro-preview"
    assert any("not in the current gemini catalog" in warning for warning in rag["warnings"])


BOTH_CONFIGURED_OPENAI_EMPTY = {
    "gemini": _snapshot("gemini", ["gemini-3.5-flash-lite"]),
    # Configured, but its catalog never synced: nothing names an OpenAI model.
    "openai": _snapshot("openai", []),
}


def test_deployment_preference_requires_a_configured_provider_with_a_model(monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "default_chat_provider", "openai")
    snapshots = {**GEMINI_ONLY, "openai": _snapshot("openai", ["openai-chat"])}
    chat = _service(snapshots).resolve_runtime_config(USER_ID, "chat")
    assert (chat.provider, chat.model) == ("openai", "openai-chat")
    for empty in (GEMINI_ONLY, BOTH_CONFIGURED_OPENAI_EMPTY):
        assert _service(empty).resolve_runtime_config(USER_ID, "chat").provider == "gemini"


def test_a_provider_switch_never_keeps_the_previous_providers_model():
    """The retest's pair: OpenAI with a Gemini-only model, from an empty catalog."""
    service = _service(BOTH_CONFIGURED_OPENAI_EMPTY)

    resolved = service.resolve_runtime_config(USER_ID, "chat", {"all": {"provider": "openai"}})

    assert resolved.provider == "gemini"
    assert resolved.model.startswith("gemini")
    assert resolved.provider_fallback == {
        "from": "openai",
        "to": "gemini",
        "reason": "model_unresolved",
    }


def test_strict_resolution_refuses_an_unresolved_provider_switch():
    service = _service(BOTH_CONFIGURED_OPENAI_EMPTY)

    with pytest.raises(StrictRuntimeResolutionError) as raised:
        service.resolve_runtime_config(
            USER_ID, "chat", {"all": {"provider": "openai"}}, allow_provider_fallback=False
        )

    assert raised.value.reason == "provider_fallback"


def test_a_provider_switch_with_a_named_model_still_switches():
    service = _service(BOTH_CONFIGURED_OPENAI_EMPTY)

    resolved = service.resolve_runtime_config(
        USER_ID, "chat", {"all": {"provider": "openai", "model": "gpt-5.6-sol"}}
    )

    assert (resolved.provider, resolved.model) == ("openai", "gpt-5.6-sol")
    assert resolved.provider_fallback is None


def test_strict_switch_rejects_a_model_missing_from_the_target_catalog():
    service = _service({**GEMINI_ONLY, "openai": _snapshot("openai", ["listed"])})
    with pytest.raises(StrictRuntimeResolutionError) as raised:
        service.resolve_runtime_config(
            USER_ID,
            "chat",
            {"all": {"provider": "openai", "model": "unlisted"}},
            allow_provider_fallback=False,
        )
    assert raised.value.reason == "provider_fallback"
