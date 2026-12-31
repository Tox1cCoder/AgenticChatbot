"""Shared pytest configuration and fixtures.

This module is auto-loaded by pytest and provides shared utilities for all tests.
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import os
import sys
import tempfile

import pytest

from tests import database_isolation

# Set this before pytest imports application modules. Client settings otherwise
# fall through to the developer's live LOCALAPPDATA profile, where enabled MCP
# processes must never be started by the test suite.
_PYTEST_RUNTIME = tempfile.TemporaryDirectory(
    prefix="sample-chatbot-pytest-",
    ignore_cleanup_errors=True,
)
os.environ["CLIENT_PROFILE_ROOT"] = _PYTEST_RUNTIME.name
atexit.register(_PYTEST_RUNTIME.cleanup)

# The suite does not trace. This must be set before ``app.core.config`` is
# imported, because that module reads the environment at import time and copies
# the LangSmith settings into LangChain's own variables -- and because
# ``load_dotenv`` does not override a variable that already exists, setting it
# here is what stops the developer's file from switching tracing on.
#
# Not a tidiness measure. A full run emits thousands of traces against the
# developer's real workspace, which exhausted a monthly unique-trace quota and
# took the authenticated canaries down with it. Test traces also polluted the
# very project an operator queries to check that no provider call became a root
# run. A test that genuinely cares about trace topology controls it locally with
# ``langsmith.run_helpers.tracing_context``; see tests/test_tool_trace_parenting.py.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

# A key is all the web search needs to reach its provider, and a developer has one.
# Set before the settings are read, as above. A test that wants a provider brings one.
os.environ["TAVILY_API_KEY"] = ""
os.environ["BRAVE_SEARCH_API_KEY"] = ""

# An unset key is resolved from the ``server_secrets`` table (app/core/server_secrets.py),
# and a configured one always wins. Fixed test values keep every token and cipher in the
# suite off the database and off the developer's real keys. tests/test_server_secrets.py
# clears them to exercise the stored and generated paths.
os.environ["SECRET_KEY"] = "pytest-signing-key-not-used-outside-the-test-suite"
os.environ["MODEL_ENCRYPTION_KEY"] = base64.urlsafe_b64encode(
    b"pytest-model-encryption-key-0000"
).decode()

# Tests that open real sessions must never reach the application database: they seed
# and delete rows by id. With TEST_DATABASE_URL set, DATABASE_URL is rebound to it
# here, before any ``app`` import, so the whole suite uses the test database. Without
# it, DB-backed tests are skipped by the gates in tests/database_isolation.py.
database_isolation.bind_suite_to_test_database()

# Client settings also read a dotenv file, defaulting to the repository's own
# .env.client. Whatever a developer keeps in that file would otherwise leak into
# the suite, so point the loader at an empty file instead.
_PYTEST_CLIENT_ENV_FILE = os.path.join(_PYTEST_RUNTIME.name, "client-settings-empty")
with open(_PYTEST_CLIENT_ENV_FILE, "w", encoding="utf-8") as _handle:
    _handle.write("")
os.environ["CLIENT_ENV_FILE"] = _PYTEST_CLIENT_ENV_FILE

# The sidecar refuses requests without its per-launch token, from a non-loopback Host
# (TestClient sends "testserver") or from a foreign Origin. Hundreds of sidecar tests
# predate that and exercise the routes behind it, so the suite turns the checks off;
# tests/client_backend/test_request_trust.py turns them on and covers them.
os.environ["CLIENT_TRUST_CHECKS_ENABLED"] = "false"


class FakePopen:
    """Minimal subprocess.Popen stub that records the command and supports wait()."""

    def __init__(self, cmd, **kwargs):
        self.cmd = cmd
        self.pid = 99999

    def wait(self):
        return 0

    def terminate(self):
        pass

    def poll(self):
        return 0


def async_double(fn):
    """Wrap a sync test-double callable so it can stand in for an async twin.

    Repositories expose ``a``-prefixed async twins alongside their sync methods.
    Test doubles are built from plain lambdas, which cannot be async, so this
    adapts one lambda to serve both call styles without duplicating it.
    """

    async def _wrapped(*args, **kwargs):
        return fn(*args, **kwargs)

    return _wrapped


# Export helpers for use in test modules
__all__ = ["FakePopen", "async_double"]


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "selector_event_loop: run this async test on a SelectorEventLoop "
        "(required for async psycopg on Windows)",
    )
    test_url = database_isolation.configured_test_database_url()
    if test_url:
        database_isolation.refuse_application_database(
            test_url, database_isolation.application_database_url()
        )


def pytest_collection_modifyitems(config, items):
    """Keep paid/networked provider contracts out of ordinary test runs."""
    if "live_provider" in config.option.markexpr:
        return
    selected = []
    deselected = []
    for item in items:
        if item.get_closest_marker("live_provider"):
            deselected.append(item)
        else:
            selected.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected


def pytest_asyncio_loop_factories(config, item):
    """Choose the event loop implementation per test, Windows only.

    Two Windows constraints pull in opposite directions and cannot be satisfied
    by one loop type:

    * async psycopg refuses to run on a ``ProactorEventLoop`` and raises
      ``InterfaceError`` at connect time, so database tests need a
      ``SelectorEventLoop`` (``app/main.py:440`` sets the equivalent policy in
      production); and
    * ``SelectorEventLoop`` cannot spawn subprocesses, which
      ``tests/client_backend/test_skill_execution_engine.py`` genuinely does.

    Proactor therefore stays the default — preserving existing behavior — and
    async database tests opt in with ``pytest.mark.selector_event_loop``.

    Returning exactly one factory matters: pytest-asyncio parametrizes across
    every factory returned, so a two-entry mapping would run each async test
    twice.
    """
    if sys.platform != "win32":
        return {"default": asyncio.new_event_loop}
    if item.get_closest_marker("selector_event_loop"):
        return {"selector": asyncio.SelectorEventLoop}
    return {"proactor": asyncio.ProactorEventLoop}


@pytest.fixture
def create_server_app():
    """``app.main.create_app``, without the trace it leaves in the process.

    Building an app points the class-wide injector map at the global container. Later
    tests expect it to name the providers of the ``Container`` class, as it does at first.
    """
    from app.core.container import Container, setup_auto_injection
    from app.main import create_app  # The first import builds an app of its own.

    yield create_app
    setup_auto_injection(Container)


@pytest.fixture
def require_test_database() -> None:
    """Skip a test (or the DB fixture that requests this) without a test database."""
    database_isolation.skip_unless_test_database()


@pytest.fixture(scope="session")
def _async_db_available() -> bool:
    """Probe the async engine once per session; never without a test database."""
    return database_isolation.async_test_database_available()


@pytest.fixture
def require_async_db(require_test_database: None, _async_db_available: bool) -> None:
    """Skip a test that needs a reachable test PostgreSQL."""
    if not _async_db_available:
        pytest.skip("TEST_DATABASE_URL is set but its PostgreSQL is not reachable")


@pytest.fixture
def forbid_sync_db_on_event_loop():
    """Record every sync-engine connection checked out while a loop is running.

    This is the invariant the async migration exists to enforce: no code reached
    from an ``async def`` may touch the sync engine, because that blocks the
    event loop and stalls every other in-flight request. Counting event-loop
    ticks proves a single call is non-blocking; this proves a whole code path is.

    Yields the list of offending call sites so a test can assert it is empty, or
    assert a known count while a migration is still in progress.
    """
    import os
    import traceback

    from sqlalchemy import event

    from app.database.session import engine

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    offenders: list[str] = []

    def _on_checkout(_dbapi_connection, _connection_record, _connection_proxy):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return  # off-loop use (Celery, Alembic, fixtures) is fine
        frames = [
            frame
            for frame in traceback.extract_stack()
            if frame.filename.startswith(project_root) and "site-packages" not in frame.filename
        ]
        offenders.append(
            " <- ".join(
                f"{os.path.relpath(frame.filename, project_root)}:{frame.lineno}"
                for frame in frames[-2:]
            )
            or "<unknown>"
        )

    event.listen(engine.pool, "checkout", _on_checkout)
    try:
        yield offenders
    finally:
        event.remove(engine.pool, "checkout", _on_checkout)


@pytest.fixture
def seeded_conversation_id(require_async_db):
    """Insert a throwaway owner and conversation, then remove them.

    Seeding goes through the sync engine so these fixtures stay usable by tests
    that are verifying the async path — the fixture is never the thing under
    test. Messages cascade with the conversation.
    """
    from uuid import uuid4

    from app.database.session import SessionLocal
    from app.models.conversation import Conversation
    from app.models.message import Message
    from app.models.user import User

    suffix = uuid4().hex[:12]
    with SessionLocal() as session:
        owner = User(
            username=f"async-fixture-{suffix}",
            email=f"async-fixture-{suffix}@example.invalid",
            password_hash="not-a-real-hash",
        )
        session.add(owner)
        session.flush()
        conversation = Conversation(owner_id=owner.id, title="async-twin-fixture")
        session.add(conversation)
        session.commit()
        conversation_id = conversation.id
        owner_id = owner.id

    yield conversation_id

    # Persisting an assistant message also enqueues a compaction job whose
    # foreign key targets (conversation_id, sequence), so dependents must go
    # before the messages they reference.
    #
    # A streamed turn now also allocates a ``generations`` row, whose
    # ``conversation_id`` is ``NO ACTION`` like ``messages`` and
    # ``hitl_interrupts``: conversation deletion is the application's business,
    # not the database's. So it is deleted here explicitly. Its
    # ``assistant_message_id`` is ``ON DELETE SET NULL``, which is why the
    # message delete below no longer needs this row gone first.
    from app.models.conversation_memory_summary import ConversationMemorySummary
    from app.models.conversation_summary_job import ConversationSummaryJob
    from app.models.generation import Generation, GenerationCommand

    with SessionLocal() as session:
        generation_ids = [
            row[0]
            for row in session.query(Generation.id)
            .filter(Generation.conversation_id == conversation_id)
            .all()
        ]
        if generation_ids:
            session.query(GenerationCommand).filter(
                GenerationCommand.generation_id.in_(generation_ids)
            ).delete(synchronize_session=False)
        session.query(Generation).filter(
            Generation.conversation_id == conversation_id
        ).delete(synchronize_session=False)
        for model in (ConversationSummaryJob, ConversationMemorySummary):
            session.query(model).filter(model.conversation_id == conversation_id).delete()
        session.query(Message).filter(Message.conversation_id == conversation_id).delete()
        session.query(Conversation).filter(Conversation.id == conversation_id).delete()
        session.query(User).filter(User.id == owner_id).delete()
        session.commit()


@pytest.fixture
def seeded_message_id(seeded_conversation_id):
    """Persist one message in the seeded conversation via the sync path."""
    from app.database.session import SessionLocal
    from app.models.enums import MessageRole
    from app.repositories.message import MessageRepository
    from app.schemas.message import MessageCreate

    repository = MessageRepository(session_factory=SessionLocal)
    message = repository.create(
        MessageCreate(
            conversation_id=seeded_conversation_id,
            role=MessageRole.user,
            content="seeded",
        )
    )
    return message.id
