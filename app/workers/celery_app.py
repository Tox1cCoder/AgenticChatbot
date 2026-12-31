import logging

from celery import Celery, signals
from celery.schedules import crontab

from app.core.config import get_settings
from app.core.server_secrets import resolve_server_secrets

settings = get_settings()

# A worker logs at INFO, where httpx writes the address of every request. An image
# search has the user's words in its address.
logging.getLogger("httpx").setLevel(logging.WARNING)

celery_app = Celery("chatbot_tasks")


@signals.worker_init.connect
@signals.worker_process_init.connect
def _resolve_server_secrets_at_worker_start(**_kwargs) -> None:
    """Resolve the keys before the first task, so no task reads the database for one.

    ``worker_init`` runs in the worker's main process, where the threads and solo
    pools run their tasks. ``worker_process_init`` runs in each prefork child,
    which already holds the parent's result when it was forked. Celery logs a
    failure here without stopping the worker; the first task that needs a key
    then raises the same error.
    """
    resolve_server_secrets()


celery_app.conf.broker_url = settings.celery_broker_url
celery_app.conf.result_backend = settings.celery_result_backend


celery_app.conf.task_serializer = "json"
celery_app.conf.accept_content = ["json"]
celery_app.conf.result_serializer = "json"
celery_app.conf.timezone = "UTC"
celery_app.conf.enable_utc = True


celery_app.conf.worker_prefetch_multiplier = settings.celery_worker_prefetch_multiplier
celery_app.conf.task_acks_late = True
celery_app.conf.task_reject_on_worker_lost = True
celery_app.conf.worker_cancel_long_running_tasks_on_connection_loss = (
    settings.celery_worker_cancel_long_running_tasks_on_connection_loss
)

celery_app.conf.broker_connection_retry = True
celery_app.conf.broker_connection_retry_on_startup = True
celery_app.conf.broker_transport_options = {
    "health_check_interval": settings.celery_broker_health_check_interval,
    "socket_keepalive": settings.celery_broker_socket_keepalive,
    "retry_on_timeout": settings.celery_broker_retry_on_timeout,
    "visibility_timeout": settings.celery_broker_visibility_timeout,
}
celery_app.conf.result_backend_transport_options = {
    "visibility_timeout": settings.celery_broker_visibility_timeout,
}
celery_app.conf.visibility_timeout = settings.celery_broker_visibility_timeout

celery_app.conf.task_time_limit = settings.celery_worker_time_limit
celery_app.conf.task_soft_time_limit = settings.celery_worker_soft_time_limit

celery_app.conf.imports = (
    "app.workers.document_processor",
    "app.workers.cleanup_tasks",
    "app.workers.conversation_compaction",
    "app.workers.model_usage",
    "app.workers.chat",
)

celery_app.conf.task_routes = {
    "app.workers.document_processor.parse_document_task": {"queue": "parse"},
    "app.workers.document_processor.index_document_task": {"queue": "index"},
    "app.workers.conversation_compaction.compact_conversation_task": {"queue": "summary"},
    "app.workers.conversation_compaction.compact_backfill_conversation_task": {"queue": "summary"},
    "app.workers.conversation_compaction.reconcile_conversation_summaries_task": {
        "queue": "summary"
    },
    "app.workers.conversation_compaction.backfill_conversation_summaries_task": {
        "queue": "summary"
    },
    "app.workers.chat.run_generation": {"queue": "chat"},
    # On the maintenance queue, not its own: a scan waiting behind long-running
    # jobs could not find the ones whose worker died.
    "app.workers.chat.reconcile_generations": {"queue": "summary"},
    "app.workers.model_usage.retry_model_usage_write_task": {"queue": "summary"},
    "app.workers.model_usage.reconcile_model_usage_task": {"queue": "summary"},
    "app.workers.model_usage.cleanup_model_usage_task": {"queue": "summary"},
    # Maintenance tasks share the summary queue. Left unrouted they land on
    # Celery's default "celery" queue, which no worker started by
    # start_worker consumes, so the beat entries fired and never ran.
    "app.workers.cleanup_tasks.cleanup_temp_files_task": {"queue": "summary"},
    "app.workers.cleanup_tasks.cleanup_abandoned_interrupts": {"queue": "summary"},
    "app.workers.cleanup_tasks.health_check_task": {"queue": "summary"},
    "app.workers.document_processor.cleanup_failed_documents": {"queue": "summary"},
}

CELERY_BEAT_SCHEDULE = {
    "reconcile-background-generations": {
        "task": "app.workers.chat.reconcile_generations",
        "schedule": 15,
        "options": {"queue": "summary"},
    },
    "reconcile-conversation-summaries": {
        "task": "app.workers.conversation_compaction.reconcile_conversation_summaries_task",
        "schedule": settings.conversation_summary_reconcile_seconds,
        "options": {"queue": "summary"},
    },
    "backfill-conversation-summaries": {
        "task": "app.workers.conversation_compaction.backfill_conversation_summaries_task",
        "schedule": 3600,
        "options": {"queue": "summary"},
    },
    "reconcile-model-usage": {
        "task": "app.workers.model_usage.reconcile_model_usage_task",
        "schedule": crontab(minute=15),
        "options": {"queue": "summary"},
    },
    "cleanup-model-usage": {
        "task": "app.workers.model_usage.cleanup_model_usage_task",
        "schedule": crontab(minute=40, hour=3),
        "options": {"queue": "summary"},
    },
}
celery_app.conf.beat_schedule.update(CELERY_BEAT_SCHEDULE)
