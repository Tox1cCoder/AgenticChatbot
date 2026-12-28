"""Which background job, if any, the running code is acting for.

A context variable rather than an argument or graph state. The places that need
it -- the checkpoint saver, a tool reservation inside a nested worker -- are
reached through LangGraph, which passes along only what is checkpointed or
public, and a lease must be neither. Tasks copy it when they are created, so
everything a turn starts acts under the same lease.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from uuid import UUID

from app.schemas.generation import BackgroundLease

__all__ = [
    "SettledJob",
    "acting_under",
    "after_settlement",
    "current_lease",
    "current_permit",
]


@dataclass(frozen=True)
class SettledJob:
    """Permission to tidy up a job that has ended, and nothing else."""

    generation_id: UUID


_permit: ContextVar[BackgroundLease | SettledJob | None] = ContextVar(
    "background_permit", default=None
)


def current_permit() -> BackgroundLease | SettledJob | None:
    return _permit.get()


def current_lease() -> BackgroundLease | None:
    """The lease this code runs under, or ``None`` in an interactive turn."""
    permit = _permit.get()
    return permit if isinstance(permit, BackgroundLease) else None


@contextmanager
def acting_under(lease: BackgroundLease) -> Iterator[None]:
    token = _permit.set(lease)
    try:
        yield
    finally:
        _permit.reset(token)


@contextmanager
def after_settlement(generation_id: UUID) -> Iterator[None]:
    """The lease is gone once a job is settled; its checkpoint can still shrink."""
    token = _permit.set(SettledJob(generation_id))
    try:
        yield
    finally:
        _permit.reset(token)
