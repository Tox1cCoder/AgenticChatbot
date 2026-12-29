"""Celery's side of durable background chat.

A message carries a generation id and nothing else. It is a hint that a job may
be ready: PostgreSQL decides whether it is and who gets it, so a message that is
late, repeated or lost costs at most one scan interval.

A worker process runs one job at a time on one event loop that lives as long as
the process, because connection pools and provider clients belong to the loop
that opened them. Nothing is opened until the first job, which on a prefork
worker is after the fork.
"""

from __future__ import annotations

import asyncio
import logging
import mmap
import os
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from typing import Any, Protocol
from uuid import UUID

from celery import signals

from app.repositories.background_lease import MAX_ACTIVE_SECONDS
from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)

__all__ = [
    "WorkerProcess",
    "dispatch_due",
    "is_draining",
    "publish_generation",
    "reconcile_generations",
    "run_generation",
]

# One byte shared with every child forked later, where ``worker_shutting_down``
# is not delivered. Shared memory rather than an Event: it is written from a
# signal handler, which must not wait for a lock a killed child still holds.
_drain: Any = mmap.mmap(-1, 1)


def is_draining() -> bool:
    """Whether this worker has been told to leave."""
    return _drain[0] != 0


@signals.worker_shutting_down.connect
def _start_draining(**_kwargs: Any) -> None:
    _drain[0] = 1


class _Jobs(Protocol):
    async def run(self, generation_id: UUID) -> str: ...


class WorkerProcess:
    """One event loop, and everything bound to it, for one worker process."""

    def __init__(self, open_jobs: Callable[[AsyncExitStack], Awaitable[_Jobs]]) -> None:
        self._open_jobs = open_jobs
        self._forget()

    def _forget(self) -> None:
        self._pid = os.getpid()
        self._loop: asyncio.Runner | None = None
        self._resources: AsyncExitStack | None = None
        self._jobs: _Jobs | None = None

    def run(self, generation_id: UUID) -> str:
        if self._pid != os.getpid():
            # Inherited through a fork. The sockets are the parent's; closing
            # them here would end the parent's sessions.
            self._forget()
        if self._jobs is None:
            self._open()
        return self._loop.run(self._jobs.run(generation_id))

    def _open(self) -> None:
        # Explicitly a selector loop: psycopg refuses the Windows default.
        self._loop = asyncio.Runner(loop_factory=asyncio.SelectorEventLoop)
        self._resources = AsyncExitStack()
        try:
            self._jobs = self._loop.run(self._open_jobs(self._resources))
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Close in reverse order of opening. Safe to repeat, and in a child."""
        loop, resources = self._loop, self._resources
        inherited = self._pid != os.getpid()
        self._forget()
        if loop is None or inherited:
            return
        try:
            loop.run(resources.aclose())
        except Exception as exc:  # noqa: BLE001 - the process is leaving regardless
            logger.warning("Chat worker did not close cleanly: %s", type(exc).__name__)
        finally:
            loop.close()


async def _open_jobs(resources: AsyncExitStack) -> _Jobs:
    from app.workers.chat_resources import open_background_jobs

    return await open_background_jobs(resources, draining=is_draining)


_process: Any = WorkerProcess(_open_jobs)


@signals.worker_process_shutdown.connect
@signals.worker_shutdown.connect
def _close_process(**_kwargs: Any) -> None:
    if _process is not None:
        _process.close()


# Explicit limits, because the ones inherited from the configuration are minutes
# long. The deadline is enforced by the heartbeat; these only end a process whose
# loop is stuck, and must come later than anything the job does about it itself.
@celery_app.task(
    name="app.workers.chat.run_generation",
    ignore_result=True,
    acks_late=True,
    soft_time_limit=MAX_ACTIVE_SECONDS + 60,
    time_limit=MAX_ACTIVE_SECONDS + 120,
)
def run_generation(generation_id: str) -> str:
    """Run one background generation, if it is there to be run."""
    try:
        parsed = UUID(str(generation_id))
    except ValueError:
        logger.warning("Dropped a background message that names no generation")
        return "invalid"
    return _process.run(parsed)


def publish_generation(generation_id: UUID) -> None:
    """Tell a worker to look at this job. Raises when the broker refuses it."""
    run_generation.apply_async(args=[str(generation_id)], retry=False)


def dispatch_due(repository: Any, publisher: Callable[[UUID], Any], *, limit: int = 100) -> int:
    """Publish every job that is due and not already being run; how many were sent.

    The jobs are deferred before they are published, so a scan that dies halfway
    delays the rest of its batch and loses none of it.
    """
    published = 0
    for generation_id in repository.defer_due(limit):
        try:
            publisher(generation_id)
        except Exception as exc:  # noqa: BLE001 - still due, so the next scan retries
            logger.warning(
                "Could not publish background generation %s: %s",
                generation_id,
                type(exc).__name__,
            )
        else:
            published += 1
    return published


@celery_app.task(name="app.workers.chat.reconcile_generations", ignore_result=True)
def reconcile_generations(limit: int = 100) -> int:
    """Find jobs whose message was lost and jobs whose worker died.

    Not gated on ``background_chat_enabled``: that setting stops new
    submissions, and work already accepted still has to be finished.
    """
    from app.core.container import get_container

    return dispatch_due(
        get_container().background_generation_repository(), publish_generation, limit=limit
    )
