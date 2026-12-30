import contextlib
import inspect
import logging
import sys
from importlib.metadata import PackageNotFoundError, version

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg import ProgrammingError
from psycopg.conninfo import make_conninfo
from psycopg_pool import AsyncConnectionPool
from sqlalchemy.dialects.postgresql.psycopg import PGDialect_psycopg
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

from app.ai.lease_guarded_saver import LeaseGuardedSaver
from app.ai.schemas import AgentMessage, AgentResponse, AgentType, MessageRole
from app.ai.workflow.contracts import (
    AgentTransition,
    OutcomeProvenance,
    PendingTransition,
    PlanningDispatch,
    ResponseOutcome,
    RoutingDecision,
    TurnIdentity,
    WorkerResult,
    WorkerTask,
    WorkflowError,
)
from app.core.config import Settings

_CHECKPOINT_ALLOWED_TYPES = (
    AgentType,
    MessageRole,
    AgentResponse,
    AgentMessage,
    # routing-v2 control-plane contracts. Every Pydantic type stored directly
    # in graph state must round-trip as its own class, never as ``dict``.
    TurnIdentity,
    RoutingDecision,
    AgentTransition,
    PendingTransition,
    OutcomeProvenance,
    ResponseOutcome,
    WorkerTask,
    WorkerResult,
    PlanningDispatch,
    WorkflowError,
)

_CHECKPOINT_ALLOWED_JSON_MODULES: list[tuple[str, ...]] = [
    (*symbol.__module__.split("."), symbol.__name__) for symbol in _CHECKPOINT_ALLOWED_TYPES
]
_CHECKPOINT_ALLOWED_MSGPACK_MODULES: list[tuple[str, str]] = [
    (symbol.__module__, symbol.__name__) for symbol in _CHECKPOINT_ALLOWED_TYPES
]

logger = logging.getLogger(__name__)


def _build_checkpoint_serializer() -> JsonPlusSerializer:
    """Build a serializer with strict JSON and MsgPack type allowlists."""
    try:
        parameters = inspect.signature(JsonPlusSerializer).parameters
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Cannot inspect the LangGraph checkpoint serializer API") from exc

    if "allowed_msgpack_modules" not in parameters:
        try:
            installed_version = version("langgraph-checkpoint")
        except PackageNotFoundError:
            installed_version = "unknown"
        raise RuntimeError(
            "Unsupported langgraph-checkpoint "
            f"{installed_version}; install langgraph-checkpoint>=4.1.1,<5.0.0 "
            f"in the active interpreter ({sys.executable})"
        )

    return JsonPlusSerializer(
        allowed_json_modules=_CHECKPOINT_ALLOWED_JSON_MODULES,
        allowed_msgpack_modules=_CHECKPOINT_ALLOWED_MSGPACK_MODULES,
    )


class CheckpointManager:
    def __init__(self, db_url: str, settings: Settings):
        try:
            url = make_url(db_url)
            if url.get_backend_name() != "postgresql":
                raise ValueError
            args, kwargs = PGDialect_psycopg().create_connect_args(url)
            self.db_url = make_conninfo(*args, **kwargs)
        except (ArgumentError, ProgrammingError, ValueError):
            raise ValueError("Invalid PostgreSQL URL for checkpoint storage") from None

        self.settings = settings
        self.checkpointer: AsyncPostgresSaver | None = None
        self._pool: AsyncConnectionPool | None = None
        self._initialized = False

        logger.debug(f"CheckpointManager initialized with schema: {settings.checkpoint_schema}")

    async def setup(self) -> None:
        """Initialize checkpoint persistence and its connection pool."""
        if self._initialized:
            return

        # Validate the dependency before allocating database resources. Older
        # serializers cannot enforce the MsgPack type allowlist.
        serde = _build_checkpoint_serializer()

        try:
            min_size = getattr(self.settings, "checkpoint_pool_min_size", 2)
            max_size = getattr(self.settings, "checkpoint_pool_max_size", 10)

            self._pool = AsyncConnectionPool(
                self.db_url,
                min_size=min_size,
                max_size=max_size,
                open=False,
                # A connection that PostgreSQL closed while it was idle is replaced
                # here, instead of failing the turn that is given it.
                check=AsyncConnectionPool.check_connection,
            )
            await self._pool.open()

            # The saver shares the pool rather than holding a dedicated connection.
            self.checkpointer = AsyncPostgresSaver(self._pool, serde=serde)

            # Run one-time setup using a temporary pooled connection
            async with self._pool.connection() as conn:
                await conn.set_autocommit(True)
                temp_saver = AsyncPostgresSaver(conn)
                await temp_saver.setup()

            self._initialized = True

        except Exception:
            # A retry builds a fresh pool, so an opened one must not outlive
            # the failed attempt holding its connections.
            if self._pool is not None:
                with contextlib.suppress(Exception):
                    await self._pool.close()
                self._pool = None
            self.checkpointer = None
            raise

    def get_checkpointer(self) -> AsyncPostgresSaver | None:
        if not self._initialized:
            return None

        return self.checkpointer

    def guard_writes(self) -> None:
        """Let only the owner of a background job write from this process.

        For a worker that runs nothing but background jobs, before anything has
        asked for the checkpointer.
        """
        if self._pool is None or self.checkpointer is None:
            raise RuntimeError("Set up the checkpoint manager before guarding its writes")
        self.checkpointer = LeaseGuardedSaver(self._pool, serde=self.checkpointer.serde)

    async def delete_thread(self, thread_id: str) -> bool:
        """Delete all persisted checkpoint rows for a LangGraph thread."""
        normalized_thread_id = str(thread_id or "").strip()
        if not normalized_thread_id:
            return False

        if not self._initialized or self.checkpointer is None:
            await self.setup()

        assert self.checkpointer is not None
        await self.checkpointer.adelete_thread(normalized_thread_id)
        return True

    async def cleanup(self) -> None:
        """Cleanup checkpoint manager and close connection pool."""
        try:
            # Close the pool
            if self._pool:
                await self._pool.close()
                self._pool = None

            self._initialized = False
            self.checkpointer = None
            logger.debug("Checkpoint manager cleaned up")
        except Exception as e:
            logger.error(f"Error during checkpoint manager cleanup: {e}", exc_info=True)
