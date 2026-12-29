"""What one background chat process opens before its first job, and closes after its last.

The API opens the same things in its lifespan, with one difference: the API
serves degraded when something is missing, and a chat worker refuses to start. A
job it cannot run properly is better left for a worker that can, and until this
returns no job has been claimed.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from contextlib import AsyncExitStack

from app.core.config import settings
from app.observability.background import close_event_tally, open_event_tally
from app.services.background_runner import BackgroundRunner

logger = logging.getLogger(__name__)

__all__ = ["open_background_jobs"]


async def open_background_jobs(
    resources: AsyncExitStack, *, draining: Callable[[], bool]
) -> BackgroundRunner:
    """Open this process's resources on ``resources`` and return its job runner."""
    if not settings.enable_langgraph_checkpoints:
        raise RuntimeError(
            "Background chat needs ENABLE_LANGGRAPH_CHECKPOINTS=true: without "
            "checkpoints a job that changes workers would start over."
        )
    # Imported here so that the parent of a prefork pool, which only routes
    # messages, never loads the agents.
    from app.core.container import get_container
    from app.core.server_secrets import resolve_server_secrets
    from app.database.async_session import dispose_async_engine
    from app.database.session import get_engine
    from app.services.background_turn import BackgroundTurnExecutor
    from app.services.client_runtime_store import close_client_runtime_store
    from app.services.generation_registry import get_generation_registry
    from app.services.generation_stop_subscriber import install_generation_stop_subscriber

    # The parent may have used this pool. Its sockets came along with the fork
    # and are still the parent's, so they are forgotten here, not closed.
    get_engine().dispose(close=False)
    resources.callback(close_event_tally)
    open_event_tally(settings.redis_url or settings.celery_broker_url)
    resources.push_async_callback(dispose_async_engine)
    await asyncio.to_thread(resolve_server_secrets)

    container = get_container()
    checkpoints = container.checkpoint_manager()
    resources.push_async_callback(checkpoints.cleanup)
    await checkpoints.setup()
    checkpoints.guard_writes()

    resources.push_async_callback(close_client_runtime_store)
    _require_shared_device_bridge()
    resources.push_async_callback(_close_mcp_sessions)
    ai_service = container.ai_service()
    await ai_service.initialize()

    bus = container.generation_control_bus()
    resources.push_async_callback(bus.close)
    await install_generation_stop_subscriber(bus)

    repository = container.background_generation_repository()
    return BackgroundRunner(
        repository=repository,
        execute=BackgroundTurnExecutor(
            messages=container.message_service(), repository=repository
        ),
        registry=get_generation_registry(),
        draining=draining,
        write_in_flight=lambda: ai_service.write_in_flight,
    )


def _require_shared_device_bridge() -> None:
    """Refuse the in-memory device store, which holds no device in this process.

    Devices connect to the API. With a store of its own, a worker would find every
    one of them away and pause turns whose device is right there.
    """
    from app.services.client_runtime_store import (
        RedisClientRuntimeStore,
        get_client_runtime_store,
        reset_client_runtime_store,
    )

    if not settings.enable_client_runtime_bridge:
        return
    if not isinstance(get_client_runtime_store(), RedisClientRuntimeStore):
        # The fallback is remembered; forget it, so the next start asks Redis again.
        reset_client_runtime_store()
        raise RuntimeError(
            "Background chat reaches devices through Redis, which is not available."
        )


async def _close_mcp_sessions() -> None:
    from app.ai.mcp_registry import get_global_mcp_manager

    manager = await get_global_mcp_manager()
    if manager:
        await manager.cleanup()
