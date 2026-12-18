"""Provider catalog TTL-staleness refresh (fixes stale model lists)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.services.provider_service import (
    PROVIDER_CATALOG_TTL_SECONDS,
    ProviderService,
    _catalog_is_stale,
)


def test_catalog_is_stale_cases():
    assert _catalog_is_stale(None) is True
    assert _catalog_is_stale("not-a-timestamp") is True
    assert _catalog_is_stale(datetime.now(UTC).isoformat()) is False
    old = datetime.now(UTC) - timedelta(seconds=PROVIDER_CATALOG_TTL_SECONDS + 60)
    assert _catalog_is_stale(old.isoformat()) is True


def _service_with_cached(status: dict):
    svc = ProviderService.__new__(ProviderService)
    svc._normalize_provider_type = lambda p: p  # type: ignore[assignment]
    svc.get_cached_provider_status = lambda user_id, provider_type: dict(status)  # type: ignore[assignment]
    return svc


@pytest.mark.asyncio
async def test_get_provider_status_refreshes_stale_but_populated_catalog():
    """A populated-but-stale catalog re-syncs so new models appear."""
    stale = (datetime.now(UTC) - timedelta(days=2)).isoformat()
    svc = _service_with_cached(
        {
            "provider_type": "gemini",
            "configured": True,
            "models": [{"id": "gemini-2.5-flash"}],
            "last_synced_at": stale,
            "sync_status": "ready",
        }
    )
    fresh_catalog = {
        "provider_type": "gemini",
        "configured": True,
        "models": [{"id": "gemini-2.5-flash"}, {"id": "gemini-3-flash-preview"}],
        "sync_status": "ready",
    }
    svc.sync_provider_models = AsyncMock(return_value=fresh_catalog)  # type: ignore[assignment]

    result = await svc.get_provider_status(
        user_id=uuid4(), provider_type="gemini", refresh_if_missing=True
    )
    svc.sync_provider_models.assert_awaited_once()
    assert any(m["id"] == "gemini-3-flash-preview" for m in result["models"])


@pytest.mark.asyncio
async def test_get_provider_status_skips_refresh_when_fresh():
    fresh = datetime.now(UTC).isoformat()
    svc = _service_with_cached(
        {
            "provider_type": "gemini",
            "configured": True,
            "models": [{"id": "gemini-2.5-flash"}],
            "last_synced_at": fresh,
            "sync_status": "ready",
        }
    )
    svc.sync_provider_models = AsyncMock()  # type: ignore[assignment]

    await svc.get_provider_status(user_id=uuid4(), provider_type="gemini", refresh_if_missing=True)
    svc.sync_provider_models.assert_not_awaited()


# --------------------------------------------------------------------------- #
# A listed model must save: validation reads the catalog the options displayed.
# --------------------------------------------------------------------------- #

_ENV_MODELS = [
    {"id": "gemini-3-flash-preview", "provider_type": "gemini", "supports_reasoning": True},
    {"id": "gemini-3.5-flash", "provider_type": "gemini", "supports_reasoning": True},
]


class _NoRows:
    """Provider repository for an account that relies on the environment key."""

    def get_by_user_and_type(self, user_id, provider_type):
        return None


def _env_key_provider_service(monkeypatch, *, fetch):
    from app.services import provider_service as module

    monkeypatch.setattr(module.settings, "gemini_api_key", "env-key")
    monkeypatch.setattr(module, "_ENV_KEY_CATALOGS", {})
    svc = ProviderService.__new__(ProviderService)
    svc.repository = _NoRows()
    svc._fetch_gemini_models = fetch  # type: ignore[assignment]
    return svc


def _model_config(provider_service, existing_row=None):
    from unittest.mock import MagicMock

    from app.services.model_config_service import ModelConfigService

    repository = MagicMock()
    repository.get_by_user_and_agent_key.return_value = existing_row
    repository.get_all_by_user.return_value = []
    return ModelConfigService(repository, provider_service), repository


async def test_env_key_catalog_is_cached_for_every_account(monkeypatch):
    """An env key has no provider row; its synced catalog is still readable afterwards."""
    svc = _env_key_provider_service(monkeypatch, fetch=AsyncMock(return_value=_ENV_MODELS))
    assert svc.get_cached_provider_status(uuid4(), "gemini")["models"] == []

    listed = await svc.get_provider_status(uuid4(), "gemini", refresh_if_missing=True)

    assert [m["id"] for m in listed["models"]] == [m["id"] for m in _ENV_MODELS]
    cached = svc.get_cached_provider_status(uuid4(), "gemini")
    assert [m["id"] for m in cached["models"]] == [m["id"] for m in _ENV_MODELS]
    assert cached["sync_status"] == "ready"


async def test_env_key_failed_refresh_keeps_the_last_catalog(monkeypatch):
    svc = _env_key_provider_service(monkeypatch, fetch=AsyncMock(return_value=_ENV_MODELS))
    await svc.sync_provider_models(uuid4(), "gemini", force_refresh=True)
    svc._fetch_gemini_models = AsyncMock(side_effect=ValueError("503"))  # type: ignore[assignment]

    with pytest.raises(ValueError):
        await svc.sync_provider_models(uuid4(), "gemini", force_refresh=True)

    cached = svc.get_cached_provider_status(uuid4(), "gemini")
    assert len(cached["models"]) == len(_ENV_MODELS)
    assert (cached["sync_status"], cached["sync_error"]) == ("error", "503")


@pytest.mark.parametrize("model", ["gemini-3-flash-preview", "gemini-3.5-flash"])
async def test_env_key_listed_model_validates_for_a_custom_agent(monkeypatch, model):
    svc = _env_key_provider_service(monkeypatch, fetch=AsyncMock(return_value=_ENV_MODELS))
    service, _ = _model_config(svc)

    effort = await service.avalidate_provider_model(uuid4(), "gemini", model)

    assert effort is None


async def test_env_key_listed_model_saves_through_model_config_patch(monkeypatch):
    svc = _env_key_provider_service(monkeypatch, fetch=AsyncMock(return_value=_ENV_MODELS))
    service, repository = _model_config(svc)

    patch = {"rag": {"provider": "gemini", "model": "gemini-3.5-flash"}}
    await service.patch_configs(uuid4(), patch)

    saved = repository.upsert.call_args.kwargs
    assert (saved["provider_type"], saved["model"]) == ("gemini", "gemini-3.5-flash")


async def test_failed_refresh_rejects_with_the_refresh_error(monkeypatch):
    fetch = AsyncMock(side_effect=ValueError("Failed to fetch Gemini models: 503"))
    svc = _env_key_provider_service(monkeypatch, fetch=fetch)
    service, _ = _model_config(svc)

    with pytest.raises(ValueError, match="catalog refresh failed: Failed to fetch Gemini"):
        await service.avalidate_provider_model(uuid4(), "gemini", "gemini-3.5-flash")


async def test_unlisted_model_is_still_rejected(monkeypatch):
    svc = _env_key_provider_service(monkeypatch, fetch=AsyncMock(return_value=_ENV_MODELS))
    service, _ = _model_config(svc)

    with pytest.raises(ValueError, match="not present in the current gemini catalog"):
        await service.avalidate_provider_model(uuid4(), "gemini", "gemini-9-ultra")


async def test_stored_key_stale_catalog_refreshes_before_validation():
    """A stored catalog that predates a new model refreshes instead of rejecting it."""
    stale = (datetime.now(UTC) - timedelta(days=2)).isoformat()
    svc = _service_with_cached(
        {
            "provider_type": "openai",
            "configured": True,
            "models": [{"id": "gpt-5.6-sol"}],
            "last_synced_at": stale,
            "sync_status": "ready",
        }
    )
    svc.sync_provider_models = AsyncMock(  # type: ignore[assignment]
        return_value={
            "provider_type": "openai",
            "configured": True,
            "models": [{"id": "gpt-5.6-sol"}, {"id": "gpt-6-luna"}],
            "sync_status": "ready",
        }
    )
    service, _ = _model_config(svc)

    await service.avalidate_provider_model(uuid4(), "openai", "gpt-6-luna")

    svc.sync_provider_models.assert_awaited_once()


async def test_validation_reads_only_the_requesting_owners_catalog():
    owner, other = uuid4(), uuid4()
    catalogs = {
        owner: {"provider_type": "openai", "configured": True, "models": []},
        other: {"provider_type": "openai", "configured": True, "models": [{"id": "gpt-6-luna"}]},
    }

    class _PerOwner:
        async def get_provider_status(self, user_id, provider_type, refresh_if_missing=False):
            return dict(catalogs[user_id])

    service, _ = _model_config(_PerOwner())

    await service.avalidate_provider_model(other, "openai", "gpt-6-luna")
    with pytest.raises(ValueError, match="not present"):
        await service.avalidate_provider_model(owner, "openai", "gpt-6-luna")
