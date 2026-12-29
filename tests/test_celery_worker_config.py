"""Celery worker startup is config-driven and uses parallel-capable pools.

Replaces the prior assertion that Windows always appends ``--pool=solo``.
"""

from __future__ import annotations

from .conftest import FakePopen


def _captured_cmds(
    monkeypatch, *, system: str, env: dict[str, str] | None = None
) -> list[list[str]]:
    """Return [parse_cmd, index_cmd, summary_cmd, chat_cmd] spawned by start_worker()."""
    spawned: list[list[str]] = []

    monkeypatch.setattr("app.workers.start_worker.os.chdir", lambda _path: None)
    monkeypatch.setattr("app.workers.start_worker.platform.system", lambda: system)
    monkeypatch.setattr("app.workers.start_worker.sys.executable", "python")

    for key in (
        "CELERY_WORKER_POOL",
        "CELERY_WORKER_CONCURRENCY",
        "CELERY_WORKER_PREFETCH_MULTIPLIER",
        "CELERY_WORKER_MAX_TASKS_PER_CHILD",
        "CELERY_WORKER_TIME_LIMIT",
        "CELERY_WORKER_SOFT_TIME_LIMIT",
    ):
        monkeypatch.delenv(key, raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)

    # Force the settings cache to rebuild so env values take effect.
    from app.core import config as _cfg

    _cfg.get_settings.cache_clear()  # type: ignore[attr-defined]

    def fake_popen(cmd, **kwargs):
        spawned.append(cmd)
        return FakePopen(cmd)

    monkeypatch.setattr("app.workers.start_worker.subprocess.Popen", fake_popen)

    from app.workers.start_worker import start_worker

    start_worker()
    return spawned


def test_windows_auto_pool_resolves_to_threads(monkeypatch):
    cmds = _captured_cmds(monkeypatch, system="Windows", env={"CELERY_WORKER_POOL": "auto"})
    assert len(cmds) == 4, "Expected parse, index, summary, and chat worker processes"
    for cmd in cmds[:3]:
        joined = " ".join(cmd)
        assert "--pool=threads" in joined
        assert "--pool=solo" not in joined


def test_linux_auto_pool_resolves_to_prefork(monkeypatch):
    cmds = _captured_cmds(monkeypatch, system="Linux", env={"CELERY_WORKER_POOL": "auto"})
    assert len(cmds) == 4
    for cmd in cmds:
        joined = " ".join(cmd)
        assert "--pool=prefork" in joined


def test_concurrency_is_configurable(monkeypatch):
    cmds = _captured_cmds(
        monkeypatch,
        system="Windows",
        env={
            "CELERY_WORKER_POOL": "threads",
            "CELERY_PARSE_CONCURRENCY": "4",
            "CELERY_INDEX_CONCURRENCY": "2",
        },
    )
    assert len(cmds) == 4
    # parse worker
    parse_joined = " ".join(cmds[0])
    assert "--concurrency=4" in parse_joined
    assert "--pool=threads" in parse_joined
    assert "--queues=parse" in parse_joined
    # index worker
    index_joined = " ".join(cmds[1])
    assert "--concurrency=2" in index_joined
    assert "--pool=threads" in index_joined
    assert "--queues=index" in index_joined
    summary_joined = " ".join(cmds[2])
    assert "--queues=summary" in summary_joined


def test_explicit_solo_remains_available(monkeypatch):
    cmds = _captured_cmds(monkeypatch, system="Windows", env={"CELERY_WORKER_POOL": "solo"})
    assert len(cmds) == 4
    for cmd in cmds:
        joined = " ".join(cmd)
        assert "--pool=solo" in joined
        assert "--concurrency=1" in joined


def test_time_limits_passed_through(monkeypatch):
    cmds = _captured_cmds(
        monkeypatch,
        system="Linux",
        env={
            "CELERY_WORKER_POOL": "prefork",
            "CELERY_WORKER_TIME_LIMIT": "120",
            "CELERY_WORKER_SOFT_TIME_LIMIT": "60",
            "CELERY_WORKER_MAX_TASKS_PER_CHILD": "5",
            "CELERY_INDEX_TIME_LIMIT": "120",
        },
    )
    assert len(cmds) == 4
    for cmd in cmds[:3]:
        joined = " ".join(cmd)
        assert "--max-tasks-per-child=5" in joined
    # parse worker time limit should be mineru_timeout + 60
    # (mineru_timeout defaults to 300 in settings, so expected value is 360)
    parse_joined = " ".join(cmds[0])
    assert "--time-limit=360" in parse_joined
    # index worker inherits time limit from celery_index_time_limit
    index_joined = " ".join(cmds[1])
    assert "--time-limit=120" in index_joined


def test_the_chat_worker_isolates_each_job_whatever_pool_is_configured(monkeypatch):
    env = {"CELERY_WORKER_POOL": "threads", "CELERY_CHAT_CONCURRENCY": "3"}
    linux = " ".join(_captured_cmds(monkeypatch, system="Linux", env=env)[3])
    windows = " ".join(_captured_cmds(monkeypatch, system="Windows", env=env)[3])

    assert "--queues=chat" in linux and "--hostname=worker-chat@%h" in linux
    assert "--pool=prefork" in linux and "--concurrency=3" in linux
    assert "--pool=solo" in windows and "--concurrency=1" in windows


def test_the_chat_worker_outlives_a_turn_and_a_broker_outage(monkeypatch):
    from app.repositories.background_lease import MAX_ACTIVE_SECONDS
    from app.workers import start_worker

    chat = _captured_cmds(monkeypatch, system="Linux")[3]
    limits = {arg.split("=")[0]: arg.split("=")[1] for arg in chat if "limit=" in arg}
    assert MAX_ACTIVE_SECONDS < int(limits["--soft-time-limit"]) < int(limits["--time-limit"])

    spawned = []
    monkeypatch.setattr(
        start_worker.subprocess, "Popen", lambda cmd, env=None: spawned.append(env)
    )
    start_worker._spawn_chat_worker("Linux", start_worker_settings())
    (env,) = spawned
    assert env["CELERY_WORKER_CANCEL_LONG_RUNNING_TASKS_ON_CONNECTION_LOSS"] == "false"
    assert len(env) > 1, "the worker still needs the inherited environment"


def start_worker_settings():
    from app.core.config import get_settings

    return get_settings()


def test_compose_runs_the_chat_worker_with_the_same_guarantees():
    from pathlib import Path

    import yaml

    from app.repositories.background_lease import MAX_ACTIVE_SECONDS

    compose = yaml.safe_load(Path("compose.yaml").read_text(encoding="utf-8"))
    worker, summary = compose["services"]["worker-chat"], compose["services"]["worker-summary"]
    command = worker["command"][-1]
    assert "--queues=chat " in command and "--pool=prefork" in command
    assert int(command.split("--soft-time-limit=")[1].split()[0]) > MAX_ACTIVE_SECONDS
    assert worker["environment"]["CELERY_HEALTH_NODE"] in command
    assert (
        worker["environment"]["CELERY_WORKER_CANCEL_LONG_RUNNING_TASKS_ON_CONNECTION_LOSS"]
        == "false"
    )
    # Uploads accepted by the API are read by whichever host runs the job.
    assert worker["volumes"] == summary["volumes"] == compose["services"]["api"]["volumes"]
    assert "uploads:/app/app/storage" in worker["volumes"]


def test_hostname_disambiguation(monkeypatch):
    """Each worker must have a distinct hostname for Celery monitoring."""
    cmds = _captured_cmds(monkeypatch, system="Linux", env={"CELERY_WORKER_POOL": "prefork"})
    assert len(cmds) == 4
    parse_joined = " ".join(cmds[0])
    index_joined = " ".join(cmds[1])
    assert "--hostname=worker-parse@%h" in parse_joined
    assert "--hostname=worker-index@%h" in index_joined
    assert "--hostname=worker-summary@%h" in " ".join(cmds[2])


def test_document_processing_service_uses_factory_provider():
    """Threaded workers MUST get a fresh DocumentProcessingService per task.

    The service caches per-run mutable state (``_extracted_images``,
    ``_mineru_output_path``). If the container ever switches the provider
    to ``providers.Singleton`` the service would leak state across
    concurrent tasks. Keep this pinned to ``providers.Factory``.
    """
    from dependency_injector import providers

    from app.core.container import Container

    provider = Container.document_processing_service
    assert isinstance(provider, providers.Factory), (
        "document_processing_service must remain a providers.Factory so each "
        "Celery task gets a fresh instance — singleton/shared state is unsafe "
        "under the threaded worker pool."
    )


def test_celery_redis_broker_resilience_is_explicit():
    """Broker resets should reconnect cleanly and avoid duplicate late-ack work."""
    from app.workers.celery_app import celery_app

    assert celery_app.conf.broker_connection_retry is True
    assert celery_app.conf.broker_connection_retry_on_startup is True
    assert celery_app.conf.worker_cancel_long_running_tasks_on_connection_loss is True

    broker_options = dict(celery_app.conf.broker_transport_options or {})
    assert broker_options["health_check_interval"] == 30
    assert broker_options["socket_keepalive"] is True
    assert broker_options["retry_on_timeout"] is True
    assert broker_options["visibility_timeout"] == 3600

    result_options = dict(celery_app.conf.result_backend_transport_options or {})
    assert result_options["visibility_timeout"] == 3600


def test_mineru_probe_only_opens_http_urls(monkeypatch):
    from types import SimpleNamespace

    from app.workers import start_worker

    opened: list[str] = []

    def fake_urlopen(url, timeout):
        opened.append(url)
        raise OSError("unreachable")

    monkeypatch.setattr(start_worker.urllib.request, "urlopen", fake_urlopen)

    start_worker._check_mineru_service(SimpleNamespace(mineru_api_url="file:///etc/passwd"))
    start_worker._check_mineru_service(SimpleNamespace(mineru_api_url="http://127.0.0.1:8765/"))

    assert opened == ["http://127.0.0.1:8765/docs"]


def test_every_beat_task_lands_on_a_queue_start_worker_consumes(monkeypatch):
    """An unrouted task goes to Celery's default "celery" queue, which none of
    the four spawned workers consume: its beat entry fires and it never runs."""
    import app.workers.cleanup_tasks  # noqa: F401 - registers its beat entries
    import app.workers.document_processor  # noqa: F401
    from app.workers.celery_app import celery_app

    consumed = {
        arg.removeprefix("--queues=")
        for cmd in _captured_cmds(monkeypatch, system="Linux")
        for arg in cmd
        if arg.startswith("--queues=")
    }
    routes = dict(celery_app.conf.task_routes)

    stranded = {}
    for entry_name, entry in celery_app.conf.beat_schedule.items():
        task_name = entry["task"]
        queue = (
            entry.get("options", {}).get("queue")
            or routes.get(task_name, {}).get("queue")
            or getattr(celery_app.tasks[task_name], "queue", None)
            or celery_app.conf.task_default_queue
        )
        if queue not in consumed:
            stranded[entry_name] = queue

    assert not stranded, f"beat entries routed to unconsumed queues: {stranded}"


def test_summary_tasks_have_dedicated_routes_and_beat_schedules():
    from app.workers.celery_app import celery_app

    routes = dict(celery_app.conf.task_routes)
    assert routes["app.workers.conversation_compaction.compact_conversation_task"] == {
        "queue": "summary"
    }
    assert routes["app.workers.conversation_compaction.reconcile_conversation_summaries_task"] == {
        "queue": "summary"
    }
    schedule = dict(celery_app.conf.beat_schedule)
    assert schedule["reconcile-conversation-summaries"]["schedule"] == 60
    assert schedule["backfill-conversation-summaries"]["options"]["queue"] == "summary"
