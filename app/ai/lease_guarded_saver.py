"""A checkpoint saver that writes only for the current owner of a background job.

LangGraph saves on a connection of its own, so checking the lease beforehand would
leave a gap in which another worker can take the job. Here the check and the save
share one transaction: the job's rows stay locked from the check until the save
commits, and a takeover, a Stop or a settlement waits its turn.

How a checkpoint is stored stays the pinned saver's business. This class opens the
transaction, checks, and hands the connection over.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import ChannelVersions, Checkpoint, CheckpointMetadata
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from app.core.background_context import SettledJob, current_permit
from app.models.generation import TERMINAL_STATUSES, WORKING_STATUSES
from app.repositories.background_lease import LeaseLost
from app.schemas.generation import BackgroundLease

__all__ = ["LeaseGuardedSaver"]

_WORKING = sorted(status.value for status in WORKING_STATUSES)
_ENDED = sorted(status.value for status in TERMINAL_STATUSES)

# Generation before work, the order every other transaction takes them in.
_LOCK_GENERATION = """
SELECT execution_epoch FROM generations
WHERE id = %s AND checkpoint_thread_id = %s AND submission_key IS NOT NULL
  AND status::text = ANY(%s)
FOR SHARE
"""
_LOCK_WORK = """
SELECT lease_expires_at, deadline_at FROM generation_work
WHERE generation_id = %s AND lease_token = %s
FOR SHARE
"""


class LeaseGuardedSaver(AsyncPostgresSaver):
    """Reads like the pinned saver; refuses a write that no live lease covers."""

    def __init__(self, pool: AsyncConnectionPool, *, serde: Any) -> None:
        super().__init__(pool, serde=serde)
        self._pool = pool

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        async with self._permitted(config) as saver:
            return await saver.aput(config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        async with self._permitted(config) as saver:
            await saver.aput_writes(config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        raise NotImplementedError("A background worker does not delete checkpoint threads")

    async def aprune(self, thread_ids: Sequence[str], *, strategy: str = "keep_latest") -> None:
        raise NotImplementedError("A background worker does not prune checkpoint threads")

    @asynccontextmanager
    async def _permitted(self, config: RunnableConfig) -> AsyncIterator[AsyncPostgresSaver]:
        thread_id = str(config["configurable"]["thread_id"])
        async with self._pool.connection() as connection, connection.transaction():
            await _require_permit(connection, thread_id)
            yield AsyncPostgresSaver(connection, serde=self.serde)


async def _require_permit(connection: AsyncConnection[Any], thread_id: str) -> None:
    permit = current_permit()
    if permit is None:
        raise LeaseLost(f"no background job covers checkpoint thread {thread_id}")
    settled = isinstance(permit, SettledJob)
    cursor = await connection.execute(
        _LOCK_GENERATION, (permit.generation_id, thread_id, _ENDED if settled else _WORKING)
    )
    row = await cursor.fetchone()
    if row is None:
        raise LeaseLost(str(permit.generation_id))
    if isinstance(permit, BackgroundLease) and not (
        row[0] == permit.epoch and await _lease_is_live(connection, permit)
    ):
        raise LeaseLost(str(permit.generation_id))


async def _lease_is_live(connection: AsyncConnection[Any], lease: BackgroundLease) -> bool:
    cursor = await connection.execute(_LOCK_WORK, (lease.generation_id, lease.token))
    row = await cursor.fetchone()
    if row is None or row[0] is None:
        return False
    expires_at, deadline_at = row
    # Asked for once the lock is held: a clock read while waiting for it would
    # call an expired lease live.
    cursor = await connection.execute("SELECT clock_timestamp()")
    (now,) = await cursor.fetchone() or (expires_at,)
    return expires_at > now and (deadline_at is None or deadline_at > now)
