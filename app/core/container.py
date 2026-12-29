"""
Dependency Injection Container.
"""

from datetime import timedelta
from uuid import UUID

from dependency_injector import containers, providers
from qdrant_client import QdrantClient

from app.ai.agents.planning_agent import PlanningAgent
from app.ai.checkpoint import CheckpointManager
from app.ai.graph import create_workflow
from app.ai.history import ConversationHistoryProvider
from app.ai.mcp_integration import MCPManager
from app.ai.mcp_registry import MCPRegistry
from app.ai.model_factory import ModelFactory
from app.ai.planning_runtime_adapter import PlanningRuntimeAdapter
from app.ai.skills_tool import get_available_skill_summaries
from app.ai.web_research.service import WebResearchService
from app.ai.workflow.routing import RoutingContextBuilder, RoutingService
from app.core.config import settings
from app.core.dependency_injection import AppAutoInjector
from app.database.async_session import TurnLockSessionLocal
from app.database.database import Database
from app.interfaces import (
    IAuthService,
    IConversationService,
    IDocumentService,
    IFeedbackService,
    IMessageService,
    IModelUsageService,
    IUserService,
)
from app.interfaces.planning_runtime_interface import IPlanningRuntimeService
from app.interfaces.task_plan_service_interface import ITaskPlanService
from app.observability.model_usage import model_usage_metrics as model_usage_metrics_singleton
from app.observability.rag import rag_metrics as rag_metrics_singleton
from app.observability.rich_images import rich_image_metrics as rich_image_metrics_singleton
from app.observability.routing import get_routing_metrics_recorder
from app.observability.web_research import web_research_metrics as web_research_metrics_singleton
from app.repositories.agent_model_config import AgentModelConfigRepository
from app.repositories.background_generation import BackgroundGenerationRepository
from app.repositories.chat_image import ChatImageRepository
from app.repositories.conversation import ConversationRepository
from app.repositories.conversation_compaction import ConversationCompactionRepository
from app.repositories.conversation_fork import ConversationForkRepository
from app.repositories.conversation_search import ConversationSearchRepository
from app.repositories.custom_agent import CustomAgentRepository
from app.repositories.document import DocumentRepository
from app.repositories.document_chunk import DocumentChunkRepository
from app.repositories.document_image import DocumentImageRepository
from app.repositories.document_index_generation import DocumentIndexGenerationRepository
from app.repositories.document_parse_artifact import DocumentParseArtifactRepository
from app.repositories.feedback import FeedbackRepository
from app.repositories.generation import GenerationRepository
from app.repositories.hitl_interrupt import HITLInterruptRepository
from app.repositories.message import MessageRepository
from app.repositories.model_provider import ModelProviderRepository
from app.repositories.model_usage import ModelUsageRepository
from app.repositories.project import ProjectRepository
from app.repositories.task_plan import TaskPlanRepository
from app.repositories.tool_approval import ToolApprovalRepository
from app.repositories.tool_approval_setting import ToolApprovalSettingRepository
from app.repositories.tool_execution_receipt import ToolExecutionReceiptRepository
from app.repositories.tool_result_blob import ToolResultBlobRepository
from app.repositories.user import UserRepository
from app.repositories.user_memory import UserMemoryRepository
from app.repositories.web_image_reference import WebImageReferenceRepository
from app.services.ai_service import AIService
from app.services.auth_service import AuthService
from app.services.background_generation import BackgroundGenerationService
from app.services.chat_image_service import ChatImageStorageService
from app.services.conversation_fork_memory import ForkMemoryPreparer
from app.services.conversation_fork_service import ConversationForkService
from app.services.conversation_service import ConversationService
from app.services.conversation_turn_coordinator import (
    ConversationTurnCoordinator,
    PostgresAdvisoryLockBackend,
)
from app.services.custom_agent_service import CustomAgentService
from app.services.document_chunk_builder import DocumentChunkBuilder
from app.services.document_index_service import DocumentIndexService
from app.services.document_parse_service import DocumentParseService
from app.services.document_processing_service import DocumentProcessingService
from app.services.document_service import DocumentService
from app.services.feedback_service import FeedbackService
from app.services.generation_control_bus import build_generation_control_bus
from app.services.generation_control_service import GenerationControlService
from app.services.generation_registry import get_generation_registry
from app.services.hitl_settings_service import HitlSettingsService
from app.services.jwt_service import JwtService
from app.services.mcp_service import MCPService
from app.services.message_service import MessageService
from app.services.model_config_service import ModelConfigService
from app.services.model_usage_service import ModelUsageService
from app.services.project_context_service import ProjectContextService
from app.services.project_service import ProjectService
from app.services.provider_service import ProviderService
from app.services.rag_cache import build_rag_exact_cache
from app.services.rag_embedding_service import (
    GeminiRAGEmbeddingService,
    SentenceTransformerRAGEmbeddingService,
)
from app.services.rag_grounding import GroundedAnswerGate
from app.services.rag_reranker import RAGReranker
from app.services.rag_retrieval import RAGRetriever
from app.services.semantic_breakpoints import EmbeddingSemanticBoundaryDetector
from app.services.task_plan_service import TaskPlanService
from app.services.tool_result_blob_service import ToolResultBlobService
from app.services.user_service import UserService
from app.services.web_image_service import WebImageService
from app.usage.recorder import ModelUsageRecorder
from app.utils.validation.conversation_validation import ConversationValidationUtils
from app.utils.validation.document_validation import DocumentValidationUtils
from app.utils.validation.feedback_validation import FeedbackValidationUtils
from app.utils.validation.message_validation import MessageValidationUtils
from app.utils.validation.task_plan_validation import TaskPlanValidationUtils
from app.utils.validation.user_validation import UserValidationUtils
from app.workers.celery_app import celery_app
from app.workers.conversation_compaction import (
    publish_conversation_compaction,
    run_conversation_compaction_now,
)


def _publish_background_generation(generation_id: UUID) -> None:
    # Imported on use: the chat worker's module in turn builds this container.
    from app.workers.chat import publish_generation

    publish_generation(generation_id)


def _build_document_chunk_builder(
    *,
    target_tokens,
    overlap_tokens,
    max_tokens,
    semantic_chunking_enabled=False,
    semantic_detector_factory=None,
):
    """Build chunking lazily so disabled semantics never initialize embeddings."""
    detector = None
    if semantic_chunking_enabled:
        if semantic_detector_factory is None:
            raise RuntimeError("semantic chunking requires a boundary detector factory")
        detector = semantic_detector_factory()
    return DocumentChunkBuilder(
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
        max_tokens=max_tokens,
        semantic_boundary_detector=detector,
    )


def _turn_lock_session():
    """A raw AsyncSession for the conversation turn lock.

    Deliberately not ``db.provided.async_session``: that is an
    ``@asynccontextmanager``, and a context-managed session closes when its
    block exits — releasing the advisory lock it was opened to hold. This
    factory hands back a session the backend keeps open from acquire to release.

    Bound to the turn-lock engine's own pool, not ``SessionLocal``'s: every
    in-flight turn holds one of these connections for its whole duration.

    A module-level function rather than the ``sessionmaker`` itself because the
    container deep-copies its provider arguments, and a ``sessionmaker`` is not
    copyable.
    """
    return TurnLockSessionLocal()


class Container(containers.DeclarativeContainer):
    """Application dependency injection container."""

    wiring_config = containers.WiringConfiguration(
        modules=[
            "app.api.auth",
            "app.api.users",
            "app.api.conversations",
            "app.api.custom_agents",
            "app.api.messages",
            "app.api.feedback",
            "app.api.documents",
            "app.api.mcp",
            "app.api.task_plans",
            "app.api.ai_sdk",
            "app.api.providers",
            "app.api.model_config",
            "app.api.projects",
        ]
    )

    # Database
    db = providers.Singleton(
        Database,
        db_url=settings.database_url,
    )

    # Qdrant client
    qdrant_client = providers.Singleton(
        QdrantClient,
        url=settings.qdrant_url,
    )

    # Model-usage ledger providers are defined here (ahead of their original
    # position) so the RAG embedding builder below can receive the recorder;
    # the embedding batches run in worker threads and record per-batch events.
    model_usage_repository = providers.Factory(
        ModelUsageRepository,
        session_factory=db.provided.session,
    )

    # Reuse the module-level Prometheus singleton (D7) instead of building a
    # second ModelUsageMetrics(), which would split the metrics registry.
    model_usage_metrics = providers.Object(model_usage_metrics_singleton)

    model_usage_recorder = providers.Singleton(
        ModelUsageRecorder,
        repository=model_usage_repository,
        metrics=model_usage_metrics,
    )

    # Active RAG embedding adapter. Selected at container-build time based on
    # ``rag_embedding_provider``. The Gemini path requires GEMINI_API_KEY and
    # uses ``gemini-embedding-2`` at the configured ``rag_embedding_dimension``.
    # The sentence_transformers fallback is for offline development only.
    def _build_rag_embedding_service(recorder=None):
        provider = (settings.rag_embedding_provider or "gemini").lower()
        if provider == "gemini":
            api_key = settings.gemini_api_key
            if not api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is required when rag_embedding_provider='gemini'"
                )
            if api_key.startswith("GEMINI_API_KEY="):
                api_key = api_key.split("=", 1)[-1].strip()
            return GeminiRAGEmbeddingService(
                api_key=api_key,
                model_name=settings.rag_embedding_model,
                dimension=settings.rag_embedding_dimension,
                query_task=settings.rag_embedding_query_task,
                embedding_batch_size=settings.rag_embedding_batch_size,
                embedding_max_concurrency=settings.rag_embedding_max_concurrency,
                recorder=recorder,
            )
        if provider == "sentence_transformers":
            from sentence_transformers import SentenceTransformer

            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
            # Load offline-first: a cached model is revalidated against
            # huggingface.co on every construction unless local_files_only is
            # set, so a slow/unreachable hub times out even when cached.
            try:
                model = SentenceTransformer(
                    settings.rag_embedding_model,
                    device=device,
                    local_files_only=True,
                )
            except OSError:
                model = SentenceTransformer(settings.rag_embedding_model, device=device)
            return SentenceTransformerRAGEmbeddingService(
                model=model,
                model_name=settings.rag_embedding_model,
                dimension=settings.rag_embedding_dimension,
            )
        raise ValueError(f"Unknown rag_embedding_provider: {settings.rag_embedding_provider}")

    rag_embedding_service = providers.Singleton(
        _build_rag_embedding_service,
        recorder=model_usage_recorder,
    )

    # Task 12: exact-match Redis caches for RAG document/query embeddings and
    # retrieval results. Disabled (NullRAGExactCache) unless
    # rag_exact_cache_enabled is true AND redis_url is configured.
    rag_exact_cache = providers.Singleton(
        build_rag_exact_cache,
        settings=providers.Object(settings),
    )

    # JWT Service
    jwt_service = providers.Factory(
        JwtService,
    )

    # Checkpoint manager
    checkpoint_manager = providers.Singleton(
        CheckpointManager,
        db_url=settings.database_url,
        settings=providers.Object(settings),
    )

    # MCP Manager - uses MCPRegistry to share instance with agents
    # This returns the sync accessor; async initialization happens via get_manager_async()
    mcp_manager = providers.Singleton(
        lambda: MCPRegistry.get_manager_sync() or MCPManager(),
    )

    # Repositories - use session factory from database
    user_repository = providers.Factory(
        UserRepository,
        session_factory=db.provided.session,
    )

    conversation_repository = providers.Factory(
        ConversationRepository,
        session_factory=db.provided.session,
        async_session_factory=db.provided.async_session,
    )

    model_usage_service: providers.Provider[IModelUsageService] = providers.Factory(
        ModelUsageService,
        repository=model_usage_repository,
        conversation_repository=conversation_repository,
        settings=providers.Object(settings),
    )

    custom_agent_repository = providers.Factory(
        CustomAgentRepository,
        session_factory=db.provided.session,
        async_session_factory=db.provided.async_session,
    )

    project_repository = providers.Factory(
        ProjectRepository,
        session_factory=db.provided.session,
        async_session_factory=db.provided.async_session,
    )

    tool_approval_setting_repository = providers.Factory(
        ToolApprovalSettingRepository,
        session_factory=db.provided.session,
    )

    # Async twins exist on the four repositories the streaming path touches.
    # The compaction repository is included because MessageRepository.acreate
    # delegates its transaction to it.
    conversation_compaction_repository = providers.Factory(
        ConversationCompactionRepository,
        session_factory=db.provided.session,
        async_session_factory=db.provided.async_session,
    )

    message_repository = providers.Factory(
        MessageRepository,
        session_factory=db.provided.session,
        async_session_factory=db.provided.async_session,
        compaction_repository=conversation_compaction_repository,
        compaction_publisher=providers.Object(publish_conversation_compaction),
    )

    feedback_repository = providers.Factory(
        FeedbackRepository,
        session_factory=db.provided.session,
    )

    document_repository = providers.Factory(
        DocumentRepository,
        session_factory=db.provided.session,
        async_session_factory=db.provided.async_session,
    )

    document_image_repository = providers.Factory(
        DocumentImageRepository,
        session_factory=db.provided.session,
    )

    document_chunk_repository = providers.Factory(
        DocumentChunkRepository,
        session_factory=db.provided.session,
    )

    document_index_generation_repository = providers.Factory(
        DocumentIndexGenerationRepository,
        session_factory=db.provided.session,
    )

    rag_retriever = providers.Factory(
        RAGRetriever,
        qdrant_client=qdrant_client,
        embedding_service=rag_embedding_service,
        chunk_repository=document_chunk_repository,
        collection_name=settings.qdrant_collection_name,
        hybrid_enabled=settings.rag_hybrid_retrieval_enabled,
        dense_candidate_limit=settings.rag_dense_candidate_limit,
        lexical_candidate_limit=settings.rag_lexical_candidate_limit,
        rrf_k=settings.rag_rrf_k,
        score_threshold=settings.rag_score_threshold,
        document_image_repository=document_image_repository,
        cache=rag_exact_cache,
        query_embedding_cache_ttl_seconds=settings.rag_query_embedding_cache_ttl_seconds,
        retrieval_cache_ttl_seconds=settings.rag_retrieval_cache_ttl_seconds,
        metrics=providers.Object(rag_metrics_singleton),
    )

    rag_reranker = providers.Singleton(
        RAGReranker,
        model_name=settings.rag_reranker_model,
        enabled=settings.enable_reranking,
        candidate_pool=settings.rag_rerank_candidate_pool,
        output_limit=settings.rag_evidence_candidate_limit,
        timeout_seconds=settings.rag_reranker_timeout_seconds,
        max_concurrency=settings.rag_reranker_max_concurrency,
        metrics=providers.Object(rag_metrics_singleton),
    )

    grounded_answer_gate = providers.Singleton(
        GroundedAnswerGate,
        providers.Object(settings.min_citation_coverage),
        metrics=providers.Object(rag_metrics_singleton),
    )

    document_parse_artifact_repository = providers.Factory(
        DocumentParseArtifactRepository,
        session_factory=db.provided.session,
    )

    task_plan_repository = providers.Factory(
        TaskPlanRepository,
        session_factory=db.provided.session,
        async_session_factory=db.provided.async_session,
    )

    model_provider_repository = providers.Factory(
        ModelProviderRepository,
        session_factory=db.provided.session,
    )

    agent_model_config_repository = providers.Factory(
        AgentModelConfigRepository,
        session_factory=db.provided.session,
    )

    tool_approval_repository = providers.Factory(
        ToolApprovalRepository,
        session_factory=db.provided.session,
    )

    tool_result_blob_repository = providers.Factory(
        ToolResultBlobRepository,
        session_factory=db.provided.session,
    )

    tool_result_blob_service = providers.Singleton(
        ToolResultBlobService,
        repository=tool_result_blob_repository,
        storage_root=providers.Object(settings.tool_result_blob_storage_dir),
        threshold_chars=providers.Object(settings.tool_result_offload_threshold_chars),
        preview_chars=providers.Object(settings.tool_result_offload_preview_chars),
        answer_share=providers.Object(settings.tool_result_offload_answer_share),
        min_result_content_chars=providers.Object(settings.tool_result_offload_min_result_chars),
    )

    chat_image_repository = providers.Factory(
        ChatImageRepository,
        session_factory=db.provided.session,
    )

    chat_image_service = providers.Singleton(
        ChatImageStorageService,
        repository=chat_image_repository,
        storage_root=providers.Object(settings.chat_images_storage_path),
        max_bytes=providers.Object(settings.chat_image_max_bytes),
    )

    web_image_reference_repository = providers.Factory(
        WebImageReferenceRepository,
        session_factory=db.provided.session,
        async_session_factory=db.provided.async_session,
    )

    web_image_service = providers.Singleton(
        WebImageService,
        repository=web_image_reference_repository,
        connect_timeout_seconds=providers.Object(settings.web_image_fetch_connect_timeout_seconds),
        read_timeout_seconds=providers.Object(settings.web_image_fetch_read_timeout_seconds),
        max_redirects=providers.Object(settings.web_image_fetch_max_redirects),
        max_bytes=providers.Object(settings.web_image_fetch_max_bytes),
        max_pixels=providers.Object(settings.web_image_fetch_max_pixels),
        metrics=providers.Object(rich_image_metrics_singleton),
    )

    web_research_service = providers.Singleton(
        WebResearchService,
        image_service=web_image_service,
        max_candidate_pool=providers.Object(settings.web_research_max_candidate_pool),
        max_candidate_catalog=providers.Object(settings.web_research_max_candidate_catalog),
        max_download_bytes=providers.Object(settings.web_research_max_download_bytes),
        max_model_bytes=providers.Object(settings.web_research_max_model_image_bytes),
        max_image_concurrency=providers.Object(settings.web_research_image_concurrency),
        pending_image_ttl=providers.Object(
            timedelta(seconds=settings.web_research_pending_image_ttl_seconds)
        ),
        metrics=providers.Object(web_research_metrics_singleton),
    )

    user_memory_repository = providers.Factory(
        UserMemoryRepository,
        session_factory=db.provided.session,
        async_session_factory=db.provided.async_session,
    )

    conversation_search_repository = providers.Factory(
        ConversationSearchRepository,
        session_factory=db.provided.session,
        async_session_factory=db.provided.async_session,
    )

    hitl_interrupt_repository = providers.Factory(
        HITLInterruptRepository,
        session_factory=db.provided.session,
    )

    # Durable mutation receipts. Async transport is required: reserving a
    # receipt happens inside a graph node, and blocking the event loop there
    # would stall every other in-flight stream.
    tool_execution_receipt_repository = providers.Factory(
        ToolExecutionReceiptRepository,
        session_factory=db.provided.session,
        async_session_factory=db.provided.async_session,
    )

    generation_repository = providers.Factory(
        GenerationRepository,
        session_factory=db.provided.session,
        async_session_factory=db.provided.async_session,
    )

    background_generation_repository = providers.Factory(
        BackgroundGenerationRepository,
        session_factory=db.provided.session,
        async_session_factory=db.provided.async_session,
    )

    # One bus per process. A Singleton because it owns a Redis connection and a
    # subscriber task: a Factory here would open one of each per request and
    # deliver a stop signal to a subscriber nobody is listening to.
    generation_control_bus = providers.Singleton(
        build_generation_control_bus,
        redis_url=settings.redis_url,
        channel=settings.generation_stop_channel,
        reconnect_backoff_seconds=settings.generation_stop_reconnect_seconds,
        max_reconnect_backoff_seconds=settings.generation_stop_max_reconnect_seconds,
    )

    generation_control_service = providers.Factory(
        GenerationControlService,
        hitl_interrupt_repository=hitl_interrupt_repository,
        background_repository=background_generation_repository,
        repository=generation_repository,
        bus=generation_control_bus,
        stop_wait_seconds=settings.generation_stop_wait_seconds,
    )

    history_provider = providers.Singleton(
        ConversationHistoryProvider,
        message_repository=message_repository,
        summary_repository=conversation_compaction_repository,
        settings=providers.Object(settings),
    )

    # Validation utils
    user_validation_utils = providers.Factory(
        UserValidationUtils,
        session_factory=db.provided.session,
    )
    conversation_validation_utils = providers.Factory(
        ConversationValidationUtils,
        session_factory=db.provided.session,
        async_session_factory=db.provided.async_session,
    )
    message_validation_utils = providers.Factory(
        MessageValidationUtils,
        session_factory=db.provided.session,
    )
    feedback_validation_utils = providers.Factory(
        FeedbackValidationUtils,
        session_factory=db.provided.session,
    )
    document_validation_utils = providers.Factory(
        DocumentValidationUtils,
        session_factory=db.provided.session,
    )
    task_plan_validation_utils = providers.Factory(
        TaskPlanValidationUtils,
        session_factory=db.provided.session,
    )

    provider_service = providers.Factory(
        ProviderService,
        provider_repository=model_provider_repository,
    )

    model_config_service = providers.Factory(
        ModelConfigService,
        repository=agent_model_config_repository,
        provider_service=provider_service,
    )

    # Serializes turns within one conversation and nothing wider. The
    # PostgreSQL advisory-lock backend is the only one durable across workers,
    # so it is the only one production accepts.
    conversation_turn_coordinator = providers.Singleton(
        ConversationTurnCoordinator,
        backend=providers.Singleton(
            PostgresAdvisoryLockBackend,
            session_factory=_turn_lock_session,
        ),
        timeout_seconds=providers.Object(settings.conversation_turn_lock_timeout_seconds),
        production=providers.Object(True),
    )

    # Fork: one repeatable-read snapshot transaction on the async transport,
    # taken under the same turn lock that serializes generation.
    conversation_fork_repository = providers.Factory(
        ConversationForkRepository,
        session_factory=db.provided.session,
        async_session_factory=db.provided.async_session,
    )

    conversation_fork_service = providers.Factory(
        ConversationForkService,
        repository=conversation_fork_repository,
        turn_coordinator=conversation_turn_coordinator,
        compaction_publisher=providers.Object(publish_conversation_compaction),
        lock_timeout_seconds=providers.Object(settings.conversation_turn_lock_timeout_seconds),
        max_messages=providers.Object(settings.conversation_fork_max_messages),
        max_bytes=providers.Object(settings.conversation_fork_max_bytes),
    )

    # A forked child's first turn: run its committed summary job under the
    # ordinary worker lease, bounded, before history is assembled.
    fork_memory_preparer = providers.Factory(
        ForkMemoryPreparer,
        repository=conversation_compaction_repository,
        runner=providers.Object(run_conversation_compaction_now),
        settings=providers.Object(settings),
    )

    # Routing-v2: the sole owner of new-turn classification. Resolved strictly
    # (no provider fallback) through the same runtime model abstraction every
    # other agent uses.
    routing_context_builder = providers.Factory(
        RoutingContextBuilder,
        history_provider=history_provider,
        document_repository=document_repository,
        settings=providers.Object(settings),
        skill_summary_provider=providers.Object(get_available_skill_summaries),
    )

    routing_service = providers.Factory(
        RoutingService,
        runtime_model_resolver=model_config_service,
        model_factory=providers.Object(ModelFactory),
        settings=providers.Object(settings),
        context_builder=routing_context_builder,
        metrics=providers.Callable(get_routing_metrics_recorder),
        usage_recorder=model_usage_recorder,
    )

    # Planning agent
    planning_agent = providers.Factory(
        PlanningAgent,
        runtime_model_resolver=model_config_service,
    )

    # Business services
    user_service: providers.Provider[IUserService] = providers.Factory(
        UserService,
        user_repository=user_repository,
        user_validation_utils=user_validation_utils,
    )

    def _get_checkpointer():
        if not settings.enable_langgraph_checkpoints:
            return None

        checkpoint_mgr = container.checkpoint_manager()
        return checkpoint_mgr.get_checkpointer()

    def _get_conversation_checkpoint_manager():
        # With checkpoints disabled startup never opens the manager and shutdown
        # never closes it, so a delete must not open its pool lazily. The
        # retention sweep deletes the threads of soft-deleted conversations.
        if not settings.enable_langgraph_checkpoints:
            return None
        return container.checkpoint_manager()

    # AI service with conditional checkpoint injection
    def _create_ai_service():
        checkpointer = Container._get_checkpointer()
        workflow_runtime = create_workflow(
            qdrant_client=container.qdrant_client(),
            embedding_service=container.rag_embedding_service(),
            checkpointer=checkpointer,
            document_repository=container.document_repository(),
            runtime_model_resolver=container.model_config_service(),
            history_provider=container.history_provider(),
            model_usage_recorder=container.model_usage_recorder(),
            chat_image_service=container.chat_image_service(),
            tool_execution_receipt_repository=container.tool_execution_receipt_repository(),
            web_research_service=container.web_research_service(),
        )
        rag_agent = getattr(workflow_runtime, "rag_agent", None)
        if rag_agent is not None:
            rag_agent.retriever = container.rag_retriever()
            rag_agent.reranker = container.rag_reranker()
            rag_agent.grounded_answer_gate = container.grounded_answer_gate()

        return AIService(
            workflow_runtime=workflow_runtime,
            conversation_repository=container.conversation_repository(),
            checkpointer=checkpointer,
            project_context_service=container.project_context_service(),
        )

    ai_service = providers.ThreadSafeSingleton(_create_ai_service)

    # Shared capability projection for agent settings and project defaults.
    custom_agent_service = providers.Factory(
        CustomAgentService,
        repository=custom_agent_repository,
        conversation_validation_utils=conversation_validation_utils,
        model_config_service=model_config_service,
        generation_registry=providers.Callable(get_generation_registry),
    )

    project_service = providers.Factory(
        ProjectService,
        repository=project_repository,
        custom_agent_repository=custom_agent_repository,
        conversation_validation_utils=conversation_validation_utils,
        custom_agent_service=custom_agent_service,
    )

    project_context_service = providers.Factory(
        ProjectContextService,
        project_repository=project_repository,
        user_memory_repository=user_memory_repository,
    )

    conversation_service: providers.Provider[IConversationService] = providers.Factory(
        ConversationService,
        conversation_repository=conversation_repository,
        user_validation_utils=user_validation_utils,
        conversation_validation_utils=conversation_validation_utils,
        ai_service=ai_service,
        checkpoint_manager=providers.Callable(_get_conversation_checkpoint_manager),
        project_service=project_service,
    )

    hitl_settings_service = providers.Factory(
        HitlSettingsService,
        repository=tool_approval_setting_repository,
    )

    planning_runtime_service: providers.Provider[IPlanningRuntimeService] = providers.Factory(
        PlanningRuntimeAdapter,
        planning_agent=planning_agent,
    )

    task_plan_service: providers.Provider[ITaskPlanService] = providers.Factory(
        TaskPlanService,
        task_plan_repository=task_plan_repository,
        conversation_validation_utils=conversation_validation_utils,
        task_plan_validation_utils=task_plan_validation_utils,
        planning_runtime=planning_runtime_service,
        conversation_repository=conversation_repository,
    )

    message_service: providers.Provider[IMessageService] = providers.Factory(
        MessageService,
        message_repository=message_repository,
        conversation_validation_utils=conversation_validation_utils,
        message_validation_utils=message_validation_utils,
        ai_service=ai_service,
        tool_approval_repository=tool_approval_repository,
        hitl_interrupt_repository=hitl_interrupt_repository,
        task_plan_service=task_plan_service,
        custom_agent_service=custom_agent_service,
        tool_approval_setting_repository=tool_approval_setting_repository,
        chat_image_service=chat_image_service,
        web_image_service=web_image_service,
        turn_coordinator=conversation_turn_coordinator,
        generation_control_service=generation_control_service,
        background_generation_repository=background_generation_repository,
        fork_memory_preparer=fork_memory_preparer,
        project_context_service=project_context_service,
    )

    background_generation_service = providers.Factory(
        BackgroundGenerationService,
        repository=background_generation_repository,
        conversation_validation_utils=conversation_validation_utils,
        turn_coordinator=conversation_turn_coordinator,
        chat_image_service=chat_image_service,
        enabled=providers.Object(settings.background_chat_enabled),
        publisher=providers.Object(_publish_background_generation),
        history_invalidator=history_provider.provided.invalidate,
        messages=message_service,
    )

    feedback_service: providers.Provider[IFeedbackService] = providers.Factory(
        FeedbackService,
        feedback_repository=feedback_repository,
        message_repository=message_repository,
        user_repository=user_repository,
        user_validation_utils=user_validation_utils,
        message_validation_utils=message_validation_utils,
        feedback_validation_utils=feedback_validation_utils,
    )

    auth_service: providers.Provider[IAuthService] = providers.Factory(
        AuthService,
        user_service=user_service,
        jwt_service=jwt_service,
    )

    document_index_service = providers.Factory(
        DocumentIndexService,
        chunk_repository=document_chunk_repository,
        generation_repository=document_index_generation_repository,
        qdrant_client=qdrant_client,
        embedding_service=rag_embedding_service,
        collection_name=settings.qdrant_collection_name,
        embedding_model_name=settings.rag_embedding_model,
        embedding_dimension=settings.rag_embedding_dimension,
        embedding_provider=settings.rag_embedding_provider,
        qdrant_upsert_batch_size=settings.qdrant_upsert_batch_size,
        document_image_repository=document_image_repository,
        multimodal_image_embeddings_enabled=settings.rag_multimodal_image_embeddings_enabled,
        cache=rag_exact_cache,
        metrics=providers.Object(rag_metrics_singleton),
    )

    semantic_boundary_detector = providers.Factory(
        EmbeddingSemanticBoundaryDetector,
        embedding_service=rag_embedding_service,
        breakpoint_percentile=settings.rag_semantic_breakpoint_percentile,
    )

    document_chunk_builder = providers.Factory(
        _build_document_chunk_builder,
        target_tokens=settings.rag_chunk_target_tokens,
        overlap_tokens=settings.rag_chunk_overlap_tokens,
        max_tokens=settings.rag_chunk_max_tokens,
        semantic_chunking_enabled=settings.rag_semantic_chunking_enabled,
        semantic_detector_factory=semantic_boundary_detector.provider,
    )

    document_parse_service = providers.Factory(
        DocumentParseService,
        settings=providers.Object(settings),
        chunk_builder=document_chunk_builder,
    )

    document_processing_service = providers.Factory(
        DocumentProcessingService,
        settings=providers.Object(settings),
        celery_app=providers.Object(celery_app),
        document_image_repository=document_image_repository,
        document_index_service=document_index_service,
        document_chunk_builder=document_chunk_builder,
        document_parse_artifact_repository=document_parse_artifact_repository,
        document_parse_service=document_parse_service,
        recorder=model_usage_recorder,
    )

    document_service: providers.Provider[IDocumentService] = providers.Factory(
        DocumentService,
        document_repository=document_repository,
        document_processing_service=document_processing_service,
        document_validation_utils=document_validation_utils,
        document_index_service=document_index_service,
    )

    mcp_service = providers.Factory(
        MCPService,
        mcp_manager=mcp_manager,
        allow_api_stdio=providers.Object(settings.mcp_allow_api_stdio),
    )


# Initialize auto-injection wiring map before container instantiation
def setup_auto_injection(container_ref: Container | type[Container] | None = None):
    target = container_ref or Container
    AppAutoInjector.setup_wiring_map(target)


setup_auto_injection(Container)


# Create global container instance
container = Container()


def get_container() -> Container:
    return container
