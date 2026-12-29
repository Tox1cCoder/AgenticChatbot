"""Run one claimed background job for as long as its lease holds.

Two tasks: the work, and a heartbeat that renews the lease. The heartbeat is also
how a worker hears what it cannot hear otherwise -- a Stop whose signal was lost,
the deadline, another worker's takeover, this process being told to leave -- and
its only answer to all of them is to cancel the work.

Cancelling is a courtesy that saves effort. What keeps a stale worker harmless is
the lease check inside every write it could still attempt.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import psycopg
from sqlalchemy import exc as sqlalchemy_errors

from app.observability.background import count_refused_write
from app.repositories.background_lease import LEASE_SECONDS, LeaseLost
from app.schemas.generation import BackgroundJob, BackgroundLease
from app.utils.cancellation import await_to_completion

logger = logging.getLogger(__name__)

__all__ = ["BackgroundRunner", "RunnerTiming", "TurnFailed"]


#: What an outage of PostgreSQL looks like from here. A statement it refused is not one:
#: that would be refused again.
_DATABASE_LOST = (
    psycopg.OperationalError,
    psycopg.InterfaceError,
    sqlalchemy_errors.OperationalError,
    sqlalchemy_errors.InterfaceError,
    sqlalchemy_errors.TimeoutError,
)


class TurnFailed(Exception):
    """The turn ended without an answer, for a reason worth telling the client."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class RunnerTiming:
    renew_seconds: float = 10.0
    lease_seconds: float = LEASE_SECONDS
    #: How often a job notices that its process is shutting down.
    tick_seconds: float = 1.0
    #: For what comes after the answer is saved, and holds no lease.
    follow_up_seconds: float = 45.0


class BackgroundRunner:
    """Claims a job, runs it under a heartbeat, and accounts for how it ended.

    ``execute`` runs the graph and settles the job itself, in one transaction
    with the answer. Whatever it leaves unsettled is ended or handed back here,
    so no outcome keeps a conversation blocked. It returns what is left to do
    afterwards, which runs without the heartbeat: there is no lease to keep.
    """

    def __init__(
        self,
        *,
        repository: Any,
        execute: Callable[[BackgroundJob], Awaitable[Callable[[], Awaitable[None]] | None]],
        registry: Any,
        timing: RunnerTiming | None = None,
        draining: Callable[[], bool] = lambda: False,
        write_in_flight: Callable[[], bool] = lambda: False,
    ) -> None:
        self._repository = repository
        self._execute = execute
        self._registry = registry
        self._timing = timing or RunnerTiming()
        self._draining = draining
        self._write_in_flight = write_in_flight

    async def run(self, generation_id: UUID) -> str:
        """Run the job if it is there to be run. Returns how that went, for logs."""
        # Counted from before the claim, so this clock runs out before the row's.
        claimed_at = asyncio.get_running_loop().time()
        lease = await await_to_completion(
            self._repository.aclaim(generation_id), on_abandoned=self._hand_back
        )
        if lease is None:
            return "not_claimed"
        try:
            outcome = await self._run_claimed(lease, claimed_at)
        except asyncio.CancelledError:
            await await_to_completion(self._repository.arelinquish(lease))
            raise
        logger.info("Background generation %s: %s", generation_id, outcome)
        return outcome

    async def _hand_back(self, lease: BackgroundLease | None) -> None:
        if lease is not None:
            await self._repository.arelinquish(lease)

    async def _run_claimed(self, lease: BackgroundLease, claimed_at: float) -> str:
        failure: str | None = "unsettled"
        follow_up = None
        refused = False
        try:
            job = await self._repository.aload(lease)
            work = await self._work_with_heartbeat(job, claimed_at)
            cancelled = work.cancelled()
            follow_up = None if cancelled else work.result()
        except Exception as error:  # noqa: BLE001 - every failure is accounted for below
            causes = _leaves(error)
            # A write refused for its lease ends like a cancellation: by a Stop,
            # the deadline, or another worker.
            cancelled = refused = any(isinstance(cause, LeaseLost) for cause in causes)
            if not cancelled and any(map(_is_lost_database, causes)):
                # As if this worker had died: the lease runs out, and a takeover
                # goes on from the last checkpoint. Takeovers are counted, so an
                # outage that does not end still ends the job.
                logger.warning("Background generation %s lost the database", lease.generation_id)
                return "database_lost"
            if not cancelled:
                failure = next(
                    (cause.reason for cause in causes if isinstance(cause, TurnFailed)),
                    "execution_failed",
                )
                # Names only: an error's message can quote the user.
                names = sorted({type(cause).__name__ for cause in causes})
                logger.error("Background generation %s failed: %s", lease.generation_id, names)
        if cancelled and self._draining():
            handed_back = await self._repository.arelinquish(lease)
            return "relinquished" if handed_back else "lease_lost"
        status = await self._repository.aconclude(lease, failure=None if cancelled else failure)
        if status is not None:
            return status.value
        if not cancelled:
            await self._finish(lease, follow_up)
            return "finished"
        # Cancelled with nothing on record to explain it, or already someone
        # else's. Only the first of those still has a lease to give back.
        handed_back = await self._repository.arelinquish(lease)
        if refused and not handed_back:
            count_refused_write()
        return "relinquished" if handed_back else "lease_lost"

    async def _finish(
        self, lease: BackgroundLease, follow_up: Callable[[], Awaitable[None]] | None
    ) -> None:
        """Do what the saved answer is complete without, for as long as it is worth."""
        if follow_up is None:
            return
        try:
            async with asyncio.timeout(self._timing.follow_up_seconds):
                await follow_up()
        except Exception as error:  # noqa: BLE001 - the answer is already saved
            logger.warning(
                "Follow-up of background generation %s was cut short: %s",
                lease.generation_id,
                type(error).__name__,
            )

    async def _work_with_heartbeat(
        self, job: BackgroundJob, claimed_at: float
    ) -> asyncio.Task[Any]:
        """Run the work to its end, or until it has to stop. Returns it finished."""
        lease = job.lease
        entry = self._registry.register(lease.generation_id, job.conversation_id, job.user_id)
        try:
            async with asyncio.TaskGroup() as group:
                work = group.create_task(self._execute(job))
                entry.task = work
                heartbeat = group.create_task(self._keep_lease(lease, work, claimed_at))
                work.add_done_callback(lambda _: heartbeat.cancel())
        finally:
            self._registry.remove(lease.generation_id)
        return work

    async def _keep_lease(
        self, lease: BackgroundLease, work: asyncio.Task[Any], claimed_at: float
    ) -> None:
        """Renew until the work ends, or cancel it when it has to end."""
        clock, timing = asyncio.get_running_loop().time, self._timing
        valid_until = claimed_at + timing.lease_seconds
        renew_at = claimed_at + timing.renew_seconds
        while True:
            await asyncio.sleep(timing.tick_seconds)
            # No await between the check and the cancel, so a write cannot begin
            # in the gap. One already sent is waited for: abandoning it would
            # leave its outcome unknown for the sake of a restart.
            if self._draining() and not self._write_in_flight():
                break
            started = clock()
            if started < renew_at:
                continue
            try:
                async with asyncio.timeout_at(valid_until):
                    alive = await self._repository.arenew(lease)
            except Exception as exc:  # noqa: BLE001 - the lease outlives a short outage
                logger.warning("Could not renew a job lease: %s", type(exc).__name__)
                if clock() + timing.tick_seconds >= valid_until:
                    break
                continue
            if not alive:
                break
            valid_until = started + timing.lease_seconds
            renew_at = started + timing.renew_seconds
        work.cancel()


def _is_lost_database(error: BaseException | None) -> bool:
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, _DATABASE_LOST):
            return True
        seen.add(id(error))
        error = error.__cause__
    return False


def _leaves(error: BaseException) -> list[BaseException]:
    if not isinstance(error, BaseExceptionGroup):
        return [error]
    return [leaf for inner in error.exceptions for leaf in _leaves(inner)]
