"""Start, kill and replace the processes of one deployment on disposable services.

The processes share PostgreSQL, Redis and the :mod:`world`, and nothing else. The
database is one of the harness's own, beside the test database, brought to the
current schema by the API's own migrations. Only the children know its address.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
import psutil
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url

from app.core.config import Settings
from tests import database_isolation
from tests.background_stack.ports import free_port
from tests.background_stack.world import MODEL, World

ROOT = Path(__file__).resolve().parents[2]
START_SECONDS = 180.0
WORKERS = 4
#: A port nothing listens on.
NOWHERE = "redis://127.0.0.1:1/0"
#: A dead worker's job is found by a scan. Production scans every 15 s.
SCAN_SECONDS = 1.0
#: The pool of a worker: the deployment's, one job each, so that a worker lost is a
#: job lost. Windows has no prefork.
PREFORK = sys.platform != "win32"
_POOL = ["--pool=prefork", "--concurrency=1"] if PREFORK else ["--pool=solo"]

#: Nothing here may reach a real provider, whatever the developer has configured.
_NO_PROVIDERS = {
    name: ""
    for name in (
        "OPENAI_API_KEY",
        "BRAVE_SEARCH_API_KEY",
        "LANGSMITH_API_KEY",
        "GOOGLE_API_KEY",
    )
}


#: ``read_mail`` says that it only reads, and this deployment believes it.
_TRUSTED_READS = {
    "read-mail": {
        "match": {"tool_origin": "server_mcp", "qualified_tool_id": "office::read_mail"},
        "trust_mcp_metadata": True,
    }
}


def neutral_environment() -> dict[str, str]:
    """This process's environment without any setting of the application.

    Whatever the developer configured has been loaded into it by now, their ``.env``
    included. The test keys are the exception: conftest.py has already put them in
    place of the real ones.
    """
    kept = {"secret_key", "model_encryption_key"}
    settings = set(Settings.model_fields) - kept
    return {name: value for name, value in os.environ.items() if name.lower() not in settings}


class Process:
    """One process of ours, and whatever it started."""

    def __init__(self, name: str, arguments: list[str], environment: dict[str, str], logs: Path):
        self.name = name
        self.log = logs / f"{name}.log"
        with self.log.open("ab") as output:
            self._popen = subprocess.Popen(
                [sys.executable, "-m", "tests.background_stack.process", *arguments],
                cwd=ROOT,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
            )
        # Kept with its start time, so that a reused process ID is never touched.
        self._process = psutil.Process(self._popen.pid)

    @property
    def alive(self) -> bool:
        return self._popen.poll() is None

    def _family(self) -> list[psutil.Process]:
        # On Windows the interpreter of a virtual environment is a child process.
        try:
            return [self._process, *self._process.children(recursive=True)]
        except psutil.NoSuchProcess:
            return []

    def kill(self) -> None:
        """End it at once. No handler runs, as when a machine loses power."""
        family = self._family()
        for process in family:
            _ignoring_the_dead(process.kill)
        psutil.wait_procs(family, timeout=10)
        self._popen.wait(timeout=10)

    def kill_children(self) -> None:
        """End only what it started, as the kernel does to a pool child out of memory."""
        family = self._family()[1:]
        for process in family:
            _ignoring_the_dead(process.kill)
        psutil.wait_procs(family, timeout=10)

    def freeze(self) -> None:
        """Stop it without ending it, as when a machine sleeps."""
        for process in self._family():
            _ignoring_the_dead(process.suspend)

    def thaw(self) -> None:
        for process in self._family():
            _ignoring_the_dead(process.resume)

    def tail(self, lines: int = 60) -> str:
        return "\n".join(self.log.read_text("utf-8", "replace").splitlines()[-lines:])


def _ignoring_the_dead(action: Any) -> None:
    with contextlib.suppress(psutil.NoSuchProcess):
        action()


class Stack:
    def __init__(self, directory: Path, world: World) -> None:
        self.directory = directory
        self.world = world
        self.api_port = free_port()
        self.workers: dict[str, Process] = {}
        self._others: dict[str, Process] = {}
        self._count = 0
        #: The rooms opened by the test that is running.
        self.rooms: list[Any] = []
        self._database = _database_url()
        self.engine: Engine = create_engine(self._database)
        config = directory / "mcp.json"
        config.write_text(json.dumps(_mcp_servers(world)), "utf-8")
        self._environment = self._child_environment(config)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.api_port}"

    def _child_environment(self, mcp_config: Path) -> dict[str, str]:
        redis_url = _redis_url()
        storage = {
            f"{kind}_STORAGE_PATH": str(self.directory / kind.lower())
            for kind in ("TEMP", "DOCUMENT_IMAGES", "CHAT_IMAGES", "PARSE_ARTIFACTS")
        }
        return {
            **neutral_environment(),
            **_NO_PROVIDERS,
            **storage,
            "DATABASE_URL": self._database,
            "REDIS_URL": redis_url,
            "CELERY_BROKER_URL": redis_url,
            "CELERY_RESULT_BACKEND": redis_url,
            "GEMINI_API_KEY": "test-key-not-real",
            "TAVILY_API_KEY": "test-key-not-real",
            "GOOGLE_GEMINI_BASE_URL": self.world.url,
            "QDRANT_URL": self.world.url,
            # The one model the fake provider lists. The default is another one.
            "RAG_AGENT_MODEL": MODEL,
            "BACKGROUND_CHAT_ENABLED": "true",
            # Offered at every step. One case finds a tool by search instead.
            "MCP_TOOL_SEARCH_PINNED_TOOLS": '["send_mail", "read_mail", "place_order"]',
            "HITL_TOOLS_REQUIRE_APPROVAL": '["place_order"]',
            "TOOL_EXECUTION_POLICIES": json.dumps(_TRUSTED_READS),
            "LANGSMITH_TRACING": "false",
            "LANGCHAIN_TRACING_V2": "false",
            "PYTHONIOENCODING": "utf-8",
            "STACK_WORLD_URL": self.world.url,
            "STACK_MCP_CONFIG": str(mcp_config),
            "STACK_SCAN_SECONDS": str(SCAN_SECONDS),
        }

    # --- processes --------------------------------------------------------------------

    def start(self) -> None:
        self.start_api()
        self._others["summary"] = self._celery("summary", "--queues=summary")
        beat = ["beat", "--loglevel=info", f"--schedule={self.directory / 'beat'}"]
        self._others["beat"] = self._spawn("beat", beat)
        for _ in range(WORKERS):
            self.add_worker()

    def _spawn(self, name: str, arguments: list[str], **overrides: str) -> Process:
        return Process(name, arguments, {**self._environment, **overrides}, self.directory)

    def _celery(self, name: str, queues: str, **overrides: str) -> Process:
        options = ["--loglevel=info", *_POOL, queues, f"--hostname={name}@stack"]
        return self._spawn(name, ["worker", *options], **overrides)

    def start_api(self, **overrides: str) -> None:
        self._others["api"] = self._spawn("api", ["api", str(self.api_port)], **overrides)
        self._until(self._api_answers, "the API to answer")

    def restart_api(self, **overrides: str) -> None:
        self._others["api"].kill()
        self.start_api(**overrides)

    def _api_answers(self) -> bool:
        if not self._others["api"].alive:
            raise AssertionError(f"the API ended:\n{self._others['api'].tail()}")
        try:
            return httpx.get(f"{self.url}/health", timeout=5).status_code == 200
        except httpx.TransportError:
            return False

    def add_worker(self, **overrides: str) -> str:
        self._count += 1
        name = f"chat{self._count}"
        self.workers[name] = self._celery(name, "--queues=chat", **overrides)
        return name

    def replace_workers(self, count: int = WORKERS, **overrides: str) -> None:
        """End every chat worker, and start ``count`` with other settings."""
        for worker in list(self.workers.values()):
            worker.kill()
            self.workers.pop(worker.name)
        for _ in range(count):
            self.add_worker(**overrides)

    def owner(self, generation_id: str) -> Process:
        """The worker process that is running this job."""
        for worker in self.workers.values():
            # Celery names the task and its arguments nowhere else.
            if worker.alive and self._runs(worker, generation_id):
                return worker
        raise AssertionError(f"no worker is running {generation_id}")

    @staticmethod
    def _runs(worker: Process, generation_id: str) -> bool:
        return f"[stack] running {generation_id}" in worker.log.read_text("utf-8", "replace")

    def lose(self, worker: Process) -> None:
        """Kill a worker and start another in its place."""
        worker.kill()
        self.workers.pop(worker.name)
        self.add_worker()

    def stop(self) -> None:
        for process in [*self.workers.values(), *self._others.values()]:
            process.thaw()
            process.kill()
        self.engine.dispose()

    def tails(self) -> str:
        everyone = {**self._others, **self.workers}
        return "\n\n".join(f"--- {name}\n{p.tail(25)}" for name, p in everyone.items())

    # --- the database -----------------------------------------------------------------

    def rows(self, statement: str, **values: Any) -> list[dict[str, Any]]:
        with self.engine.connect() as connection:
            return [dict(row) for row in connection.execute(text(statement), values).mappings()]

    def run(self, statement: str, **values: Any) -> None:
        with self.engine.begin() as connection:
            connection.execute(text(statement), values)

    @contextlib.contextmanager
    def database_outage(self) -> Iterator[None]:
        """End every connection of the application, and refuse new ones."""
        name = make_url(self._database).database
        server = create_engine(os.environ["TEST_DATABASE_URL"], isolation_level="AUTOCOMMIT")
        self.engine.dispose()
        try:
            with server.connect() as connection:
                connection.execute(text(f'ALTER DATABASE "{name}" ALLOW_CONNECTIONS false'))
                connection.execute(
                    text(
                        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                        "WHERE datname = :name"
                    ),
                    {"name": name},
                )
                try:
                    yield
                finally:
                    connection.execute(text(f'ALTER DATABASE "{name}" ALLOW_CONNECTIONS true'))
        finally:
            server.dispose()

    def lease(self, generation_id: str) -> dict[str, Any]:
        (row,) = self.rows(
            "SELECT lease_token, lease_expires_at, recovery_count FROM generation_work "
            "WHERE generation_id = :id",
            id=UUID(generation_id),
        )
        return row

    def expire_lease(self, generation_id: str) -> None:
        """Let the lease of a lost worker run out now instead of within 45 s."""
        self.run(
            "UPDATE generation_work SET lease_expires_at = clock_timestamp(), "
            "next_dispatch_at = clock_timestamp() WHERE generation_id = :id",
            id=UUID(generation_id),
        )

    @staticmethod
    def _until(condition: Any, what: str, timeout: float = START_SECONDS) -> None:
        deadline = time.monotonic() + timeout
        while not condition():
            if time.monotonic() > deadline:
                raise AssertionError(f"waited {timeout:.0f} s for {what}")
            time.sleep(0.2)


def _mcp_servers(world: World) -> dict[str, Any]:
    office = {
        "transport": "streamable_http",
        "url": f"{world.url}/mcp",
        "enabledByDefault": True,
        "description": "Read and send e-mail",
    }
    return {"schemaVersion": 2, "servers": {"office": office}}


def _redis_url() -> str:
    """An index of the harness's own, nine above the one the tests were given."""
    server, index = os.environ["TEST_REDIS_URL"].rsplit("/", 1)
    return f"{server}/{int(index or 0) + 9}"


def _database_url() -> str:
    """The harness's own empty database. Created on the test server when missing."""
    test_url = make_url(os.environ["TEST_DATABASE_URL"])
    name = f"{test_url.database}_stack"
    url = test_url.set(database=name).render_as_string(hide_password=False)
    database_isolation.refuse_application_database(
        url, database_isolation.application_database_url()
    )
    server = create_engine(test_url, isolation_level="AUTOCOMMIT")
    with server.connect() as connection:
        found = connection.execute(
            text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": name}
        ).scalar()
        if not found:
            connection.execute(text(f'CREATE DATABASE "{name}"'))
    server.dispose()
    stack = create_engine(url)
    with stack.begin() as connection:
        if connection.execute(text("SELECT to_regclass('public.users')")).scalar():
            # Jobs an interrupted run left behind would be picked up by this one.
            connection.execute(text("TRUNCATE users CASCADE"))
    stack.dispose()
    return url
