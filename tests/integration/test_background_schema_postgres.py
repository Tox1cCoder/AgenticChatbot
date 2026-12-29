"""The durable-chat revision upgrades a populated database without rewriting it.

Runs Alembic in a subprocess against throwaway databases on the test server: the
suite's own database is already at some revision, and an upgrade in this process
would run with whatever settings the suite has bound.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import IntegrityError

ROOT = Path(__file__).resolve().parents[2]
_PREVIOUS_HEAD = "c4f1a7b9d2e6"


def _alembic(url: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=ROOT,
        env={**os.environ, "DATABASE_URL": url, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _upgrade(url: str, revision: str) -> None:
    result = _alembic(url, "upgrade", revision)
    assert result.returncode == 0, result.stderr[-3000:]


@pytest.fixture()
def database() -> Iterator[tuple[str, Engine]]:
    """A database of its own, so the revision under test starts from a known state."""
    base = os.getenv("TEST_DATABASE_URL")
    if not base:
        pytest.skip("TEST_DATABASE_URL is required for PostgreSQL integration tests")
    name = f"durable_schema_{uuid4().hex[:12]}"
    admin = create_engine(base, isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.execute(text(f'CREATE DATABASE "{name}"'))
    url = make_url(base).set(database=name).render_as_string(hide_password=False)
    engine = create_engine(url)
    try:
        yield url, engine
    finally:
        engine.dispose()
        with admin.connect() as connection:
            connection.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
        admin.dispose()


def _seed_foreground(engine: Engine) -> dict[str, object]:
    ids = {
        name: uuid4() for name in ("user", "conversation", "generation", "command", "receipt")
    }
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO users (id, username, email, password_hash, created_at, updated_at) "
                "VALUES (:id, :name, :email, 'x', now(), now())"
            ),
            {
                "id": ids["user"],
                "name": f"u-{ids['user']}",
                "email": f"{ids['user']}@example.test",
            },
        )
        connection.execute(
            text(
                "INSERT INTO conversations (id, owner_id, title, created_at, updated_at) "
                "VALUES (:id, :owner, 't', now(), now())"
            ),
            {"id": ids["conversation"], "owner": ids["user"]},
        )
        connection.execute(
            text(
                "INSERT INTO generations (id, logical_turn_id, checkpoint_thread_id, user_id, "
                "conversation_id, status) VALUES (:id, 'turn-1', 'thread-1', :u, :c, 'running')"
            ),
            {"id": ids["generation"], "u": ids["user"], "c": ids["conversation"]},
        )
        connection.execute(
            text(
                "INSERT INTO generation_commands (id, generation_id, idempotency_key, action, "
                "fence) VALUES (:id, :g, 'stop-key-1', 'stop', 1)"
            ),
            {"id": ids["command"], "g": ids["generation"]},
        )
        connection.execute(
            text(
                "INSERT INTO tool_execution_receipts (id, execution_key, status, user_id, "
                "conversation_id, turn_id, thread_id, dispatch_id, task_id, tool_call_id, "
                "qualified_tool_id, provider_idempotency, created_at, updated_at) VALUES "
                "(:id, :key, 'outcome_unknown', :u, :c, 'turn-1', 'thread-1', 'd', 't', 'call', "
                "'mcp::write', false, now(), now())"
            ),
            {
                "id": ids["receipt"],
                "key": "k" * 64,
                "u": ids["user"],
                "c": ids["conversation"],
            },
        )
    return ids


def test_an_upgrade_leaves_foreground_rows_as_they_were(database) -> None:
    url, engine = database
    _upgrade(url, _PREVIOUS_HEAD)
    ids = _seed_foreground(engine)

    _upgrade(url, "head")

    with engine.connect() as connection:
        generation = connection.execute(
            text(
                "SELECT id, status::text, submission_key, submission_digest, reserved_reply_id "
                "FROM generations"
            )
        ).one()
        command = connection.execute(
            text(
                "SELECT id, idempotency_key, action::text, request_fingerprint "
                "FROM generation_commands"
            )
        ).one()
        receipt = connection.execute(
            text(
                "SELECT id, execution_key, status::text, operation_digest, claim_token "
                "FROM tool_execution_receipts"
            )
        ).one()
        work = connection.execute(text("SELECT count(*) FROM generation_work")).scalar_one()

    assert tuple(generation) == (ids["generation"], "running", None, None, None)
    assert tuple(command) == (ids["command"], "stop-key-1", "stop", None)
    assert tuple(receipt) == (ids["receipt"], "k" * 64, "outcome_unknown", None, None)
    assert work == 0, "a foreground generation must not become background work"


def test_the_active_turn_index_still_admits_one_generation(database) -> None:
    url, engine = database
    _upgrade(url, "head")
    ids = _seed_foreground(engine)

    with (
        pytest.raises(IntegrityError, match="uq_generations_active_per_conversation"),
        engine.begin() as connection,
    ):
        connection.execute(
            text(
                "INSERT INTO generations (id, logical_turn_id, checkpoint_thread_id, user_id, "
                "conversation_id, status, submission_key) VALUES "
                "(:id, 'turn-2', 'thread-2', :u, :c, 'starting', 'send-intent-0002')"
            ),
            {"id": uuid4(), "u": ids["user"], "c": ids["conversation"]},
        )


def test_a_submission_key_is_unique_per_owner_and_conversation(database) -> None:
    url, engine = database
    _upgrade(url, "head")
    ids = _seed_foreground(engine)
    insert = text(
        "INSERT INTO generations (id, logical_turn_id, checkpoint_thread_id, user_id, "
        "conversation_id, status, submission_key) VALUES "
        "(:id, :turn, 'thread', :u, :c, 'completed', :key)"
    )

    def values(turn: str, key: str | None) -> dict[str, object]:
        return {
            "id": uuid4(),
            "turn": turn,
            "u": ids["user"],
            "c": ids["conversation"],
            "key": key,
        }

    with engine.begin() as connection:
        connection.execute(insert, values("turn-a", "send-intent-0001"))
        # Foreground rows carry no key and must never collide with each other.
        connection.execute(insert, values("turn-b", None))
        connection.execute(insert, values("turn-c", None))

    with (
        pytest.raises(IntegrityError, match="uq_generation_submission"),
        engine.begin() as connection,
    ):
        connection.execute(insert, values("turn-d", "send-intent-0001"))


def test_a_fresh_database_reaches_one_head_that_matches_the_models(database) -> None:
    url, engine = database
    _upgrade(url, "head")

    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "app" / "alembic"))
    heads = ScriptDirectory.from_config(config).get_heads()
    assert len(heads) == 1

    check = _alembic(url, "check")
    assert check.returncode == 0, check.stdout + check.stderr[-3000:]

    due = {index["name"]: index for index in inspect(engine).get_indexes("generation_work")}
    assert due["ix_generation_work_due"]["column_names"] == ["next_dispatch_at"]


def test_the_expected_head_does_not_block_deleting_that_message(database) -> None:
    """It is a comparison value. A foreign key would let a job veto a deletion."""
    url, engine = database
    _upgrade(url, "head")

    foreign_keys = inspect(engine).get_foreign_keys("generation_work")
    referred = {key["referred_table"] for key in foreign_keys}

    assert referred == {"generations"}
