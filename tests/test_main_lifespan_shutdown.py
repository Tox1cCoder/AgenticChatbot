"""The API closes what startup opened, however far startup got.

Everything goes through the public context manager. The sidecar's equivalent is
``tests/client_backend/test_lifespan_shutdown.py``.
"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest

from app import main


class _Closable:
    def __init__(self, name: str, order: list[str], *, fail: bool = False) -> None:
        self.closed = 0
        self._name = name
        self._order = order
        self._fail = fail

    def _close(self) -> None:
        self.closed += 1
        self._order.append(self._name)
        if self._fail:
            raise ConnectionError("redis://:hunter2@10.0.0.5 went away")


class _CheckpointManager(_Closable):
    async def setup(self) -> None:
        return None

    async def cleanup(self) -> None:
        self._close()


class _Bus(_Closable):
    async def close(self) -> None:
        self._close()


class _Qdrant(_Closable):
    def close(self) -> None:
        self._close()


class _IndexService:
    def ensure_collection(self) -> None:
        return None


class _Container:
    def __init__(self, *, failing_bus: bool = False) -> None:
        self.order: list[str] = []
        self.checkpoint = _CheckpointManager("checkpoint", self.order)
        self.bus = _Bus("bus", self.order, fail=failing_bus)
        self.qdrant = _Qdrant("qdrant", self.order)
        self.resolved: list[str] = []

    def _resolve(self, name: str, instance):
        self.resolved.append(name)
        return instance

    def checkpoint_manager(self):
        return self._resolve("checkpoint_manager", self.checkpoint)

    def generation_control_bus(self):
        return self._resolve("generation_control_bus", self.bus)

    def qdrant_client(self):
        return self._resolve("qdrant_client", self.qdrant)

    def generation_repository(self):
        return self._resolve("generation_repository", object())

    def document_index_service(self):
        return _IndexService()


async def _noop(*_args, **_kwargs) -> None:
    return None


async def _build_nothing():
    raise AssertionError("shutdown asked for an MCP manager that did not exist")


@pytest.fixture
def lifespan_with(monkeypatch):
    """Run the real lifespan against a fake container, database work stubbed.

    What it closes besides the clients reports to ``container.order`` too.
    """
    import app.ai.mcp_registry as mcp_registry
    import app.database.async_session as async_session
    import app.services.generation_stop_subscriber as stop_subscriber

    for name in (
        "_verify_async_database_ready",
        "init_database_migrations",
        "_reclaim_orphaned_generations",
        "init_server_secrets",
        "init_agents",
    ):
        monkeypatch.setattr(main, name, _noop)
    monkeypatch.setattr(main, "_ensure_selector_event_loop", lambda: None)
    monkeypatch.setattr(main, "_log_widget_runtime_status", lambda: None)
    monkeypatch.setattr(main.settings, "enable_client_runtime_bridge", False)
    monkeypatch.setattr(main, "open_event_tally", lambda _url: None)
    monkeypatch.setattr(mcp_registry.MCPRegistry, "_instance", None)
    monkeypatch.setattr(mcp_registry, "get_global_mcp_manager", _build_nothing)
    monkeypatch.setattr(stop_subscriber, "install_generation_stop_subscriber", _noop)

    def _use(container: _Container, *, checkpoints: bool = True) -> None:
        def closes(name: str):
            async def close(*_args) -> None:
                container.order.append(name)

            return close

        monkeypatch.setattr(main, "_terminalize_own_generations", closes("generations"))
        monkeypatch.setattr(main, "close_client_runtime_store", closes("runtime_store"))
        monkeypatch.setattr(async_session, "dispose_async_engine", closes("engine"))
        monkeypatch.setattr(main, "close_event_tally", lambda: container.order.append("tally"))
        monkeypatch.setattr(main.settings, "enable_langgraph_checkpoints", checkpoints)
        monkeypatch.setattr(main, "get_container", lambda: container)

    return _use


async def test_shutdown_closes_the_clients_startup_opened(lifespan_with):
    container = _Container()
    lifespan_with(container)

    async with main.lifespan(main.app):
        assert container.bus.closed == 0

    assert container.checkpoint.closed == 1
    assert container.bus.closed == 1
    assert container.qdrant.closed == 1


async def test_one_failing_close_does_not_skip_the_others(lifespan_with, caplog):
    container = _Container(failing_bus=True)
    lifespan_with(container)

    with caplog.at_level(logging.WARNING, logger="app.main"):
        async with main.lifespan(main.app):
            pass

    assert container.bus.closed == 1
    assert container.checkpoint.closed == 1
    assert container.qdrant.closed == 1
    messages = [record.getMessage() for record in caplog.records]
    assert any("generation_control_bus" in m and "ConnectionError" in m for m in messages)
    assert not any("hunter2" in m for m in messages)


async def test_shutdown_never_builds_a_client_startup_did_not(lifespan_with):
    """With checkpoints disabled startup never builds the manager, so shutdown
    must not construct one just to close it."""
    container = _Container()
    lifespan_with(container, checkpoints=False)

    async with main.lifespan(main.app):
        pass

    assert "checkpoint_manager" not in container.resolved
    assert container.checkpoint.closed == 0
    assert container.bus.closed == 1


async def test_a_second_run_closes_only_its_own_clients(lifespan_with):
    first, second = _Container(), _Container()

    for container in (first, second):
        lifespan_with(container)
        async with main.lifespan(main.app):
            pass

    for container in (first, second):
        closed = (container.bus.closed, container.qdrant.closed, container.checkpoint.closed)
        assert closed == (1, 1, 1)


async def test_exception_in_lifespan_still_closes(lifespan_with):
    container = _Container()
    lifespan_with(container)

    with pytest.raises(RuntimeError, match="abort"):
        async with main.lifespan(main.app):
            raise RuntimeError("abort")

    assert (container.bus.closed, container.qdrant.closed, container.checkpoint.closed) == (1, 1, 1)


async def test_a_failed_startup_closes_what_it_had_opened(lifespan_with, monkeypatch):
    container = _Container()
    lifespan_with(container)

    async def fail() -> None:
        raise RuntimeError("no agents")

    monkeypatch.setattr(main, "init_agents", fail)

    with pytest.raises(RuntimeError, match="no agents"):
        async with main.lifespan(main.app):
            raise AssertionError("served without agents")

    assert container.order == ["checkpoint", "runtime_store", "engine"]
    # Nothing later in startup was built just to be closed.
    assert container.resolved == ["checkpoint_manager"]


async def test_the_database_that_refused_startup_is_let_go(lifespan_with, monkeypatch):
    container = _Container()
    lifespan_with(container)

    async def fail() -> None:
        raise RuntimeError("no database")

    monkeypatch.setattr(main, "_verify_async_database_ready", fail)

    with pytest.raises(RuntimeError, match="no database"):
        async with main.lifespan(main.app):
            raise AssertionError("served without a database")

    assert container.order[-1] == "engine"


async def test_failing_closes_do_not_hide_why_the_server_stopped(
    lifespan_with, monkeypatch, caplog
):
    container = _Container(failing_bus=True)
    lifespan_with(container)
    monkeypatch.setattr(main.settings, "enable_client_runtime_bridge", True)

    def refuse() -> None:
        raise ConnectionError("no Redis")

    async def break_down(*_args, **_kwargs) -> None:
        raise ValueError("sweep")

    monkeypatch.setattr(main, "close_event_tally", refuse)
    monkeypatch.setattr(main, "periodic_session_cleanup_task", break_down)

    with (
        caplog.at_level(logging.WARNING, logger="app.main"),
        pytest.raises(RuntimeError, match="abort") as stopped,
    ):
        async with main.lifespan(main.app):
            await asyncio.sleep(0)
            raise RuntimeError("abort")

    assert stopped.value.__context__ is None
    assert container.checkpoint.closed == container.qdrant.closed == 1
    assert container.order[-1] == "engine"
    for name in ("generation_control_bus", "event tally", "device session sweep"):
        assert name in caplog.text


async def test_running_turns_end_first_and_the_database_goes_last(lifespan_with):
    container = _Container()
    lifespan_with(container)

    async with main.lifespan(main.app):
        assert container.order == []

    assert container.order[0] == "generations"
    assert container.order[-1] == "engine"
    assert sorted(container.order) == sorted(
        ["generations", "tally", "bus", "qdrant", "checkpoint", "runtime_store", "engine"]
    )


async def test_the_repository_that_ends_turns_was_resolved_at_startup(lifespan_with):
    container = _Container()
    lifespan_with(container)

    async with main.lifespan(main.app):
        built = list(container.resolved)

    assert "generation_repository" in built
    assert container.resolved == built


async def test_the_session_cleanup_task_has_ended_when_the_lifespan_has(
    lifespan_with, monkeypatch
):
    container = _Container()
    lifespan_with(container)
    monkeypatch.setattr(main.settings, "enable_client_runtime_bridge", True)

    async def clean_forever(*_args, **_kwargs) -> None:
        container.order.append("cleaning")
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            container.order.append("cleaned")

    monkeypatch.setattr(main, "periodic_session_cleanup_task", clean_forever)

    async with main.lifespan(main.app):
        await asyncio.sleep(0)

    assert container.order.index("cleaned") < container.order.index("runtime_store")


async def test_an_existing_mcp_manager_is_cleaned_up(lifespan_with, monkeypatch):
    from app.ai.mcp_registry import MCPRegistry

    container = _Container()
    lifespan_with(container)

    async def cleanup() -> None:
        container.order.append("mcp")

    async with main.lifespan(main.app):
        # Built by the first turn that needed it.
        monkeypatch.setattr(MCPRegistry, "_instance", SimpleNamespace(cleanup=cleanup))

    assert "mcp" in container.order
    assert container.order.index("mcp") < container.order.index("engine")


async def test_checkpoint_manager_is_closed_even_when_its_setup_failed(lifespan_with):
    """A failed setup can leave a pool half-built; cleanup is what releases it."""
    container = _Container()

    async def _failing_setup() -> None:
        raise RuntimeError("database unreachable")

    container.checkpoint.setup = _failing_setup
    lifespan_with(container)

    async with main.lifespan(main.app):
        pass

    assert container.checkpoint.closed == 1
