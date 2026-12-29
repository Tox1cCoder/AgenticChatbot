"""The queue between one producer and one SSE response, for both origins.

What each adapter makes of it is in ``test_stream_backpressure.py``.
"""

from __future__ import annotations

import asyncio
import contextlib

import pytest

from shared.streaming import drain_one_at_a_time

PING = object()
FOREVER = 30.0


def _producer(queue: asyncio.Queue, *items, then: BaseException | None = None) -> asyncio.Task:
    async def produce() -> None:
        for item in items:
            await queue.put(item)
        if then is not None:
            raise then

    return asyncio.create_task(produce())


async def _all(queue, producer, interval: float = FOREVER) -> list:
    async with asyncio.timeout(2):
        return [item async for item in drain_one_at_a_time(queue, producer, interval, PING)]


async def test_everything_queued_arrives_in_order_and_then_it_ends():
    queue = asyncio.Queue(maxsize=1)

    assert await _all(queue, _producer(queue, *range(20))) == list(range(20))


async def test_a_producer_with_nothing_to_say_ends_it():
    queue = asyncio.Queue(maxsize=1)

    assert await _all(queue, _producer(queue)) == []


async def test_what_was_queued_before_a_failure_still_arrives():
    """The failure is the adapter's to report; it reads it from the task."""
    queue = asyncio.Queue(maxsize=1)
    producer = _producer(queue, "a", "b", then=ConnectionError("gone"))

    assert await _all(queue, producer) == ["a", "b"]
    assert isinstance(producer.exception(), ConnectionError)


async def test_a_producer_that_ends_while_the_reader_waits_ends_it():
    queue = asyncio.Queue(maxsize=1)
    finish = asyncio.Event()
    producer = asyncio.create_task(finish.wait())
    reader = asyncio.create_task(_all(queue, producer))
    await asyncio.sleep(0.01)

    finish.set()

    assert await reader == []


async def test_silence_yields_the_heartbeat_and_loses_nothing():
    queue = asyncio.Queue(maxsize=1)
    speak = asyncio.Event()

    async def produce() -> None:
        await speak.wait()
        await queue.put("late")

    seen = []
    producer = asyncio.create_task(produce())
    async with asyncio.timeout(2):
        async for item in drain_one_at_a_time(queue, producer, 0.001, PING):
            seen.append(item)
            if seen.count(PING) == 3:
                speak.set()

    assert [item for item in seen if item is not PING] == ["late"]


async def test_closing_it_leaves_no_task_behind():
    queue = asyncio.Queue(maxsize=1)
    producer = asyncio.create_task(asyncio.Event().wait())
    before = asyncio.all_tasks()
    items = drain_one_at_a_time(queue, producer, 0.001, PING)
    assert await anext(items) is PING

    await items.aclose()

    assert asyncio.all_tasks() == before
    producer.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await producer


@pytest.mark.parametrize("item", [None, False, "", 0])
async def test_a_falsy_item_is_an_item(item):
    queue = asyncio.Queue(maxsize=1)

    assert await _all(queue, _producer(queue, item)) == [item]
