"""The queue between a producer task and the SSE response it feeds.

The server's AI SDK adapter and the sidecar's proxy both read their source in a
task of its own, so that comments still go out while it is silent.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator
from typing import Any


async def drain_one_at_a_time(
    queue: asyncio.Queue[Any],
    producer: asyncio.Task[Any],
    interval: float,
    heartbeat: Any,
) -> AsyncGenerator[Any, None]:
    """Yield queued items in order, or ``heartbeat`` after ``interval`` of silence.

    Ends once the producer has finished and everything it queued is delivered.
    Completion is read from the task itself, never from a sentinel the producer
    would have to enqueue -- into a full queue, from ``finally``, possibly while
    being cancelled. How the producer ended is left for the caller to read.
    """
    getter: asyncio.Future[Any] | None = None
    try:
        while True:
            if getter is None:
                if not queue.empty():
                    yield queue.get_nowait()
                    continue
                if producer.done():
                    return
                getter = asyncio.ensure_future(queue.get())
            waiting = {getter} if producer.done() else {getter, producer}
            await asyncio.wait(waiting, timeout=interval, return_when=asyncio.FIRST_COMPLETED)
            if getter.done():
                item = getter.result()
                getter = None
                yield item
            elif producer.done():
                if queue.empty():
                    return
            else:
                yield heartbeat
    finally:
        if getter is not None:
            getter.cancel()
            # Let it finish unwinding, so no task outlives the stream.
            with contextlib.suppress(asyncio.CancelledError):
                await getter
