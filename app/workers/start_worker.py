import logging
import os
import platform
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

CHAT_TASKS_PER_CHILD = 200


def _check_mineru_service(settings) -> None:
    """Log a prominent warning if mineru_api_url is configured but unreachable."""
    url = str(getattr(settings, "mineru_api_url", "") or "").strip()
    if not url:
        return  # Not configured — cold-start mode, no check needed

    # urlopen also follows file:// and ftp://; only an HTTP service is probed.
    if urllib.parse.urlsplit(url).scheme.lower() not in {"http", "https"}:
        logger.warning("MINERU_API_URL must be an http(s) URL; not probing %r", url)
        return

    probe_url = url.rstrip("/") + "/docs"  # mineru-api serves FastAPI /docs
    try:
        with urllib.request.urlopen(probe_url, timeout=5) as resp:  # noqa: S310 - scheme checked
            if resp.status < 400:
                logger.info("MinerU service at %s is reachable.", url)
                return
    except Exception:
        logger.debug("MinerU probe of %s failed", probe_url, exc_info=True)

    logger.warning(
        "\n"
        "╔══════════════════════════════════════════════════════════╗\n"
        "║  WARNING: MinerU API service is NOT reachable            ║\n"
        "║  MINERU_API_URL = %s\n"
        "║  Document parsing will fail until the service is running.║\n"
        "║  Start it: scripts/start_mineru_service.ps1              ║\n"
        "╚══════════════════════════════════════════════════════════╝",
        url,
    )


def _resolve_worker_pool(configured_pool: str, system: str) -> str:
    """Resolve the configured pool name, expanding 'auto' per platform.

    Windows defaults to ``threads`` because the legacy ``solo`` pool runs
    one task at a time, which makes batch uploads serialize even when
    concurrency is set. Linux defaults to ``prefork`` for stronger
    isolation in production.
    """
    pool = (configured_pool or "auto").strip().lower()
    if pool != "auto":
        return pool
    return "threads" if system == "Windows" else "prefork"


def _build_worker_cmd(
    queues: str,
    concurrency: int,
    pool: str,
    time_limit: int,
    soft_time_limit: int,
    label: str,
    settings,
    max_tasks_per_child: int | None = None,
) -> list[str]:
    """Return the argv list for a single Celery worker process."""
    return [
        sys.executable,
        "-m",
        "celery",
        "-A",
        "app.workers.celery_app",
        "worker",
        "--loglevel=info",
        f"--queues={queues}",
        f"--pool={pool}",
        f"--concurrency={concurrency}",
        f"--hostname=worker-{label}@%h",
        "--max-tasks-per-child="
        f"{max_tasks_per_child or settings.celery_worker_max_tasks_per_child}",
        f"--time-limit={time_limit}",
        f"--soft-time-limit={soft_time_limit}",
    ]


def _spawn_worker(
    queues: str,
    concurrency: int,
    pool: str,
    time_limit: int,
    soft_time_limit: int,
    label: str,
    settings,
    max_tasks_per_child: int | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.Popen:
    """Start a Celery worker subprocess for *queues* and return its Popen handle.

    ``env`` adds to the inherited environment rather than replacing it.
    """
    cmd = _build_worker_cmd(
        queues=queues,
        concurrency=concurrency,
        pool=pool,
        time_limit=time_limit,
        soft_time_limit=soft_time_limit,
        label=label,
        settings=settings,
        max_tasks_per_child=max_tasks_per_child,
    )
    print(f"Starting {label} worker: queues={queues} pool={pool} concurrency={concurrency}")
    print(f"Command [{label}]:", " ".join(cmd))
    return subprocess.Popen(cmd, env={**os.environ, **env} if env else None)


def _spawn_chat_worker(system: str, settings) -> subprocess.Popen:
    """Start the background chat worker.

    Its pool is not configurable. A job owns its process's event loop and has to
    be killable on its own, and threads offer neither; Windows has no prefork, so
    it runs one job at a time.
    """
    from app.repositories.background_lease import MAX_ACTIVE_SECONDS

    windows = system == "Windows"
    return _spawn_worker(
        queues="chat",
        concurrency=1 if windows else settings.celery_chat_concurrency,
        pool="solo" if windows else "prefork",
        time_limit=MAX_ACTIVE_SECONDS + 120,
        soft_time_limit=MAX_ACTIVE_SECONDS + 60,
        label="chat",
        settings=settings,
        # Opening a process loads every agent, and duplicate deliveries count as
        # tasks, so recycling after a handful would mostly be start-up.
        max_tasks_per_child=CHAT_TASKS_PER_CHILD,
        # A running job does not need the broker, and its redelivered message
        # finds the lease taken. Cancelling it would throw the turn away.
        env={"CELERY_WORKER_CANCEL_LONG_RUNNING_TASKS_ON_CONNECTION_LOSS": "false"},
    )


def start_worker():
    """Start parse, index, summary, and chat Celery workers using config-driven flags.

    Spawns four parallel worker processes:
    - parse worker  : consumes the ``parse`` queue, concurrency from celery_parse_concurrency
    - index worker  : consumes the ``index`` queue, concurrency from celery_index_concurrency
    - summary worker: consumes the ``summary`` queue with durable PostgreSQL leases
    - chat worker   : consumes the ``chat`` queue, concurrency from celery_chat_concurrency

    Dev-mode tip: for a minimal single-process setup start Celery manually with
    ``celery -A app.workers.celery_app worker -Q parse,index,summary,chat -P solo``
    to handle all queues.
    """
    project_root = Path(__file__).parent.parent.parent
    os.chdir(project_root)

    # Defer settings import until invocation so test monkeypatches of env
    # vars are picked up via ``get_settings.cache_clear()``.
    from app.core.config import get_settings

    settings = get_settings()
    _check_mineru_service(settings)

    system = platform.system()
    pool = _resolve_worker_pool(settings.celery_worker_pool, system)

    parse_concurrency = settings.celery_parse_concurrency
    index_concurrency = settings.celery_index_concurrency
    summary_concurrency = max(1, settings.celery_worker_concurrency)
    if pool == "solo":
        # The solo pool only ever runs one task at a time. Clamp both
        # concurrency values so the printed banner does not mislead.
        parse_concurrency = 1
        index_concurrency = 1
        summary_concurrency = 1

    p_parse = _spawn_worker(
        queues="parse",
        concurrency=parse_concurrency,
        pool=pool,
        time_limit=settings.mineru_timeout + 60,
        soft_time_limit=settings.mineru_timeout + 30,
        label="parse",
        settings=settings,
    )
    p_index = _spawn_worker(
        queues="index",
        concurrency=index_concurrency,
        pool=pool,
        time_limit=settings.celery_index_time_limit,
        soft_time_limit=max(1, settings.celery_index_time_limit - 30),
        label="index",
        settings=settings,
    )
    p_summary = _spawn_worker(
        queues="summary",
        concurrency=summary_concurrency,
        pool=pool,
        time_limit=settings.conversation_summary_timeout_seconds + 30,
        soft_time_limit=settings.conversation_summary_timeout_seconds + 15,
        label="summary",
        settings=settings,
    )

    p_chat = _spawn_chat_worker(system, settings)

    workers = [p_parse, p_index, p_summary, p_chat]
    print(
        f"Workers started (PIDs: parse={p_parse.pid}, index={p_index.pid}, "
        f"summary={p_summary.pid}, chat={p_chat.pid})"
    )

    try:
        for process in workers:
            process.wait()
    except KeyboardInterrupt:
        print("\nShutting down workers...")
        for process in workers:
            if process.poll() is None:
                process.terminate()
        for process in workers:
            process.wait()
    except Exception as e:
        print(f"Error waiting for workers: {e}")
        for process in workers:
            if process.poll() is None:
                process.terminate()
        raise


if __name__ == "__main__":
    start_worker()
