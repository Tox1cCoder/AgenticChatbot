import asyncio
import inspect
import logging
import sys
from collections.abc import Callable
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from datetime import UTC, datetime
from functools import partial
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from redis import Redis

from app.api import (
    ai_sdk_router,
    auth_router,
    chat_images_router,
    client_devices_router,
    conversations_router,
    custom_agents_conversation_router,
    custom_agents_router,
    device_runtime_router,
    documents_router,
    feedback_router,
    health_router,
    hitl_router,
    mcp_router,
    messages_router,
    model_config_router,
    model_usage_router,
    projects_router,
    providers_router,
    task_plans_router,
    tool_result_blobs_router,
    users_router,
    web_images_router,
    widgets_router,
)
from app.core.build_info import resolve_build_info
from app.core.config import settings
from app.core.container import (
    get_container,
    setup_auto_injection,
)
from app.core.server_secrets import resolve_server_secrets
from app.database.migrations import upgrade_database
from app.database.session import SessionLocal, get_engine
from app.observability.background import close_event_tally, open_event_tally
from app.services.client_device_service import periodic_session_cleanup_task
from app.services.client_runtime_store import close_client_runtime_store
from app.utils.exception_handler import register_exception_handlers
from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)


async def _close(name: str, close: Callable[[], Any]) -> None:
    """Close one thing startup opened.

    A failure is only logged: raised from a callback of the exit stack it would
    replace the reason the server is stopping.
    """
    try:
        result = close()
        if inspect.isawaitable(result):
            await result
    except Exception as exc:  # noqa: BLE001 - shutdown proceeds regardless
        logger.warning("%s did not close cleanly at shutdown: %s", name, type(exc).__name__)


async def _close_mcp_manager() -> None:
    from app.ai.mcp_registry import MCPRegistry

    # The one that exists, if any. Asking for "the" manager would start its servers.
    manager = MCPRegistry.get_manager_sync()
    if manager is not None:
        await manager.cleanup()
        logger.info("MCP sessions closed cleanly")


async def _dispose_async_engine() -> None:
    from app.database.async_session import dispose_async_engine

    await dispose_async_engine()
    logger.info("Async database connections closed cleanly")


async def _stop_task(task: asyncio.Task) -> None:
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


async def init_database_migrations():
    """Apply pending Alembic migrations before serving requests."""
    await asyncio.to_thread(upgrade_database)


async def init_server_secrets():
    """Resolve the signing and encryption keys once, after the migrations.

    Afterwards no request reads the database for a key. A failure is fatal on
    purpose: serving without a key would mean signing or encrypting with none.
    """
    await asyncio.to_thread(resolve_server_secrets)


async def init_checkpoint_tables(resources: AsyncExitStack) -> bool:
    """Initialize LangGraph checkpoint tables at application startup."""
    if not settings.enable_langgraph_checkpoints:
        logger.info("LangGraph checkpoints disabled in settings")
        return False

    try:
        checkpoint_manager = get_container().checkpoint_manager()
        # Before setup: one that fails can leave a pool half-built.
        resources.push_async_callback(_close, "checkpoint_manager", checkpoint_manager.cleanup)
        await checkpoint_manager.setup()
    except Exception as e:
        logger.warning("Checkpoint table setup failed: %s", type(e).__name__)
        return False
    return True


async def init_agents():
    """Pre-warm agents by initializing their tools at startup."""
    try:
        container = get_container()
        ai_service = container.ai_service()

        await ai_service.initialize()

    except Exception as e:
        logger.error(f"Failed to initialize agents: {e}")


def _log_widget_runtime_status():
    """Log whether Redis-backed widget storage is available."""
    redis_url = settings.redis_url or settings.celery_broker_url
    if not redis_url:
        logger.warning(
            "Widget runtime: no Redis URL configured - "
            "live widget flows require Redis when the widgets MCP server runs out-of-process"
        )
        return
    try:
        r = Redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=2)
        r.ping()
        r.close()
        logger.info("Widget runtime: Redis-backed storage active (%s)", redis_url.split("@")[-1])
    except Exception as e:
        logger.warning("Widget runtime: Redis unavailable (%s) - widget flows will be degraded", e)


def _ensure_qdrant_collection(resources: AsyncExitStack) -> None:
    """Bootstrap the Qdrant collection through DocumentIndexService.

    Single owner of collection bootstrap after Phase 11. Reads
    ``settings.qdrant_collection_name`` and ``settings.rag_embedding_dimension``
    from the same source as the rest of the indexing path, so a misconfigured
    deployment surfaces immediately at startup.
    """
    try:
        container = get_container()
        # The same Singleton the index service below is built with.
        resources.push_async_callback(_close, "qdrant_client", container.qdrant_client().close)
        index_service = container.document_index_service()
        index_service.ensure_collection()
        logger.info(
            "Qdrant collection ready: %s (dim=%d)",
            settings.qdrant_collection_name,
            settings.rag_embedding_dimension,
        )
    except Exception as exc:
        logger.warning(
            "ensure_collection failed at startup: %s. Indexing will retry on first write.",
            exc,
        )


def _selector_loop_error(loop: Any, *, platform: str = sys.platform) -> str | None:
    """Return an operator-facing error if ``loop`` cannot serve psycopg async pools.

    Pure so it can be tested without owning the running loop.

    uvicorn (0.46+) hard-codes ``ProactorEventLoop`` for non-subprocess launches
    on Windows, ignoring the policy set at the top of this module. psycopg's
    async mode refuses that loop, and the application now opens an async
    SQLAlchemy engine unconditionally (``app.database.async_session``), so on
    that loop *every* request's database call fails while the server still
    reports healthy. ``reload``/``workers`` launches are unaffected — subprocess
    launches get a ``SelectorEventLoop``.
    """
    if platform != "win32":
        return None
    if not isinstance(loop, asyncio.ProactorEventLoop):
        return None
    return (
        "This server is running on a ProactorEventLoop, which psycopg async "
        "pools cannot use. Every database call on the async engine would fail. "
        "Launch with reload/workers (subprocess mode), or start via the uvicorn "
        "Server API after setting asyncio.WindowsSelectorEventLoopPolicy(), e.g.:\n"
        "  asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())\n"
        "  asyncio.run(uvicorn.Server(uvicorn.Config('app.main:app')).serve())"
    )


def _ensure_selector_event_loop():
    """Fail fast when the server loop cannot run psycopg async pools.

    Applies on every Windows launch. It is deliberately not gated on
    ``enable_langgraph_checkpoints``: the async engine that serves ordinary
    requests needs the selector loop even when checkpoints are disabled.
    """
    error = _selector_loop_error(asyncio.get_running_loop())
    if error:
        raise RuntimeError(error)


async def _verify_async_database_ready() -> None:
    """Probe the async engine and check the connection budget at startup.

    Ordinary requests are served by the async engine, so an unusable async pool
    means every request fails while the process still answers ``/health``.
    Failing here — before migrations, agents, and MCP servers start — makes that
    a single clear message instead of a flood of per-request errors.
    """
    from app.database.readiness import resolve_connection_budget, verify_async_engine_ready
    from app.database.session import engine as sync_engine

    readiness = await verify_async_engine_ready()
    if not readiness.ok:
        raise RuntimeError(
            "The async database engine is not usable, so no request could be "
            f"served: {readiness.error}. Check DATABASE_URL, database "
            "reachability, and (on Windows) that the server runs on a "
            "SelectorEventLoop."
        )

    # Reported per worker on purpose. The real worker count belongs to the
    # launch command (uvicorn --workers), and mirroring it into a setting here
    # would create a second number that can silently disagree with it.
    budget = resolve_connection_budget(
        sync_pool=sync_engine.pool.size(),
        sync_overflow=sync_engine.pool._max_overflow,  # noqa: SLF001 - no public accessor
        async_pool=settings.db_pool_size,
        async_overflow=settings.db_max_overflow,
        turn_lock_pool=settings.conversation_turn_lock_pool_size,
        workers=1,
    )
    description = budget.describe(max_connections=readiness.max_connections)
    if budget.exceeds(max_connections=readiness.max_connections):
        # A warning, not a failure: the worst case is rarely reached, and
        # refusing to boot over a capacity estimate would be worse than serving.
        logger.warning(
            "Over-subscribed %s. Lower DB_POOL_SIZE/DB_MAX_OVERFLOW or raise max_connections.",
            description,
        )
    else:
        logger.info("Verified %s", description)


async def _subscribe_generation_stop_signals(resources: AsyncExitStack) -> None:
    """Attach this worker's registry to the generation stop bus.

    Without it the bus published into a void: a Stop landing on a worker other
    than the streaming one transitioned the row and interrupted nothing. Stop
    is still correct without this — the row is the authority and each worker
    checks it at its own tool and model boundaries — but a worker blocked
    inside a provider call has no check point coming, and this is what reaches
    it.
    """
    from app.services.generation_stop_subscriber import install_generation_stop_subscriber

    try:
        bus = get_container().generation_control_bus()
        resources.push_async_callback(_close, "generation_control_bus", bus.close)
        await install_generation_stop_subscriber(bus)
    except Exception as exc:  # noqa: BLE001 - degrades to the durable path
        logger.warning(
            "Generation stop signals are not subscribed on this worker: %s",
            type(exc).__name__,
        )


async def _reclaim_orphaned_generations() -> None:
    """Free conversations whose last turn was abandoned by a departed worker.

    ``uq_generations_active_per_conversation`` admits one active row per
    conversation, so a row left active by a worker that died blocks that
    conversation permanently -- the next question's INSERT raises
    ``UniqueViolation`` and the API reports ``conversation_turn_conflict``,
    which no retry can clear because no worker exists to finish the turn.

    A warning rather than a failure. Conversations staying blocked is bad; a
    process that refuses to serve anything because a cleanup query failed is
    worse.
    """
    from app.services.generation_reaper import reclaim_orphaned_generations

    try:
        container = get_container()
        await reclaim_orphaned_generations(container.generation_repository())
    except Exception as exc:  # noqa: BLE001 - never block startup over cleanup
        logger.warning(
            "Abandoned generations were not reclaimed, so a conversation whose "
            "worker died may still refuse new turns: %s",
            type(exc).__name__,
        )


async def _terminalize_own_generations(repository: Any) -> None:
    """Fail this worker's still-active generations before the process exits.

    The ordinary case, not an exceptional one: uvicorn's reloader replaces the
    serving child on every code change, and a Ctrl-C during a turn does the
    same thing. Resolving it here means the process that knows it is leaving
    records the outcome, instead of leaving a later startup to infer it.
    """
    from app.services.generation_reaper import terminalize_own_generations

    try:
        await terminalize_own_generations(repository)
    except Exception as exc:  # noqa: BLE001 - shutdown proceeds regardless
        logger.warning(
            "This worker's active generations were not terminalized: %s",
            type(exc).__name__,
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start the process, and close in reverse whatever that opened.

    Each cleanup is registered before the step that could fail after opening
    something, so a startup that stops halfway leaves nothing behind either.
    """
    _ensure_selector_event_loop()
    async with AsyncExitStack() as resources:
        # Last to go: the cleanups above it may still write to the database.
        resources.push_async_callback(_close, "async database engine", _dispose_async_engine)
        await _verify_async_database_ready()
        await init_database_migrations()
        await init_server_secrets()
        await _reclaim_orphaned_generations()
        # Built by whoever first needs them, from init_agents to the last turn.
        resources.push_async_callback(_close, "client runtime store", close_client_runtime_store)
        resources.push_async_callback(_close, "MCP manager", _close_mcp_manager)
        app.state.checkpoints_ready = await init_checkpoint_tables(resources)
        await init_agents()
        _log_widget_runtime_status()
        _ensure_qdrant_collection(resources)
        await _subscribe_generation_stop_signals(resources)
        resources.push_async_callback(
            _close, "event tally", partial(asyncio.to_thread, close_event_tally)
        )
        open_event_tally(settings.redis_url or settings.celery_broker_url)
        if settings.enable_client_runtime_bridge:
            sweep = periodic_session_cleanup_task(
                SessionLocal,
                interval_seconds=settings.client_runtime_heartbeat_interval_seconds,
            )
            task = asyncio.create_task(sweep)
            resources.push_async_callback(_close, "device session sweep", partial(_stop_task, task))
        # First to go, while the database is certainly still reachable: a turn
        # still streaming when the process was told to leave would otherwise
        # block its conversation until the next startup swept it. Background
        # turns belong to their workers and are not touched.
        resources.push_async_callback(
            _terminalize_own_generations, get_container().generation_repository()
        )
        yield


def create_app() -> FastAPI:
    container = get_container()

    setup_auto_injection(container)

    container.wire(
        modules=[
            "app.api.auth",
            "app.api.users",
            "app.api.conversations",
            "app.api.messages",
            "app.api.feedback",
            "app.api.documents",
            "app.api.mcp",
            "app.api.task_plans",
            "app.api.ai_sdk",
            "app.api.providers",
            "app.api.model_config",
            "app.api.model_usage",
            "app.api.client_devices",
            "app.api.device_runtime",
            "app.api.widgets",
        ]
    )

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=settings.app_description,
        debug=settings.api_debug,
        lifespan=lifespan,
    )

    # Attach container to app for dependency injection
    app.container = container

    # Bearer tokens travel in a header, so "*" never needs credentials; only an
    # explicit origin list is trusted with them. An empty list is the local-dev
    # default and keeps any-origin without credentials (production is refused
    # an empty or wildcard list by the settings validator).
    configured = [origin for origin in settings.cors_origins if origin]
    explicit = [origin for origin in configured if origin != "*"]
    use_explicit = bool(explicit) and "*" not in configured
    app.add_middleware(
        CORSMiddleware,
        allow_origins=explicit if use_explicit else ["*"],
        allow_credentials=use_explicit,
        allow_methods=["*"],
        allow_headers=["*"],
        allow_private_network=True,
        expose_headers=["x-vercel-ai-ui-message-stream"],
    )

    # Register centralized exception handlers
    register_exception_handlers(app)

    # Include routers
    app.include_router(auth_router)
    app.include_router(users_router)
    app.include_router(conversations_router)
    app.include_router(projects_router)
    app.include_router(custom_agents_router)
    app.include_router(custom_agents_conversation_router)
    # AI SDK aliases: same handlers re-mounted under /ai.
    app.include_router(custom_agents_router, prefix="/ai")
    app.include_router(custom_agents_conversation_router, prefix="/ai")
    app.include_router(messages_router)
    app.include_router(feedback_router)
    app.include_router(health_router)
    app.include_router(documents_router)
    app.include_router(mcp_router)
    app.include_router(hitl_router)
    app.include_router(task_plans_router)
    app.include_router(ai_sdk_router)
    app.include_router(providers_router)
    app.include_router(model_config_router)
    app.include_router(model_usage_router)
    app.include_router(client_devices_router)
    app.include_router(device_runtime_router)
    app.include_router(tool_result_blobs_router)
    app.include_router(chat_images_router)
    app.include_router(web_images_router)
    app.include_router(widgets_router)
    app.add_api_route("/", root, methods=["GET"])
    app.add_api_route("/health", health_check, methods=["GET"])
    app.add_api_route("/health/celery", health_check_celery, methods=["GET"])
    app.add_api_route("/health/redis", health_check_redis, methods=["GET"])
    app.add_api_route("/health/qdrant", health_check_qdrant, methods=["GET"])
    app.add_api_route("/health/all", health_check_all, methods=["GET"])

    return app


async def root():
    """Root endpoint"""
    return {
        "message": "Welcome to the Sample Chatbot API",
        "version": settings.app_version,
        "docs_url": "/docs",
        "health_check": "/health",
    }


async def health_check(request: Request):
    """Basic health check, including the build this process is running.

    The build identity makes a stale process immediately distinguishable from
    current source when an endpoint's behavior is disputed.
    """
    build = resolve_build_info()
    if settings.background_chat_enabled and not getattr(
        request.app.state, "checkpoints_ready", False
    ):
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "message": "Background chat checkpoints unavailable",
                **build,
            },
        )
    return {"status": "healthy", "message": "OK", **build}


# The three dependency probes below are synchronous network clients. They run
# in a worker thread: on the event loop, Celery's inspect broadcast alone
# stalled every other request for its whole reply timeout. The routes are
# unauthenticated, so a failure reports the exception class only: connection
# errors carry hosts, ports and sometimes credentialed URLs.


def _probe_celery() -> dict[str, Any]:
    try:
        active_workers = celery_app.control.inspect().active()
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": type(e).__name__,
            "message": "Failed to connect to Celery",
        }
    if not active_workers:
        return {
            "status": "unhealthy",
            "workers": [],
            "worker_count": 0,
            "message": "No active Celery workers found",
        }
    worker_names = list(active_workers.keys())
    return {
        "status": "healthy",
        "workers": worker_names,
        "worker_count": len(worker_names),
        "message": f"{len(worker_names)} Celery worker(s) active",
    }


def _probe_redis() -> dict[str, Any]:
    redis_client = None
    try:
        redis_client = Redis.from_url(settings.celery_broker_url, decode_responses=True)
        if redis_client.ping():
            return {"status": "healthy", "message": "Redis connection successful"}
        return {"status": "unhealthy", "message": "Redis ping failed"}
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": type(e).__name__,
            "message": "Failed to connect to Redis",
        }
    finally:
        if redis_client is not None:
            redis_client.close()


def _probe_qdrant() -> dict[str, Any]:
    client = None
    try:
        from qdrant_client import QdrantClient

        client = QdrantClient(url=settings.qdrant_url)
        collections = client.get_collections()
        collection_exists = any(
            c.name == settings.qdrant_collection_name for c in collections.collections
        )
        if not collection_exists:
            return {
                "status": "unhealthy",
                "message": f"Collection '{settings.qdrant_collection_name}' not found",
            }
        info = client.get_collection(settings.qdrant_collection_name)
        return {
            "status": "healthy",
            "collection": settings.qdrant_collection_name,
            # qdrant-client removed ``CollectionInfo.vectors_count``; reading it
            # raised, so a reachable Qdrant always reported "Failed to connect"
            # and /health/all was permanently degraded. One vector per point.
            "vectors_count": info.points_count,
            "message": "Qdrant connection successful",
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": type(e).__name__,
            "message": "Failed to connect to Qdrant",
        }
    finally:
        if client is not None:
            client.close()


async def health_check_celery():
    """Check Celery worker health"""
    return await asyncio.to_thread(_probe_celery)


async def health_check_redis():
    """Check Redis connection health"""
    return await asyncio.to_thread(_probe_redis)


async def health_check_qdrant():
    return await asyncio.to_thread(_probe_qdrant)


async def health_check_all():
    """Check health of all services"""
    timestamp = datetime.now(UTC).isoformat()

    celery_health = await health_check_celery()

    redis_health = await health_check_redis()

    qdrant_health = await health_check_qdrant()

    all_healthy = (
        celery_health.get("status") == "healthy"
        and redis_health.get("status") == "healthy"
        and qdrant_health.get("status") == "healthy"
    )

    return {
        "status": "healthy" if all_healthy else "degraded",
        "timestamp": timestamp,
        "services": {
            "celery": celery_health,
            "redis": redis_health,
            "qdrant": qdrant_health,
        },
        "message": ("All services healthy" if all_healthy else "One or more services unhealthy"),
    }


app = create_app()
engine = get_engine()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    from shared.dev_reload import reload_dirs

    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
        reload_dirs=reload_dirs(),
    )
