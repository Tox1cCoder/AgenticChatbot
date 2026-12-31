"""
Client runtime bridge service.

Maintains the authenticated outbound runtime connection to the canonical server:
- registers the current device
- opens the persistent WebSocket
- syncs tool and skill catalogs
- executes client-local MCP tool requests
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import platform
from contextlib import suppress
from datetime import UTC, datetime
from typing import Any

import httpx
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED
from websockets.exceptions import (
    ConnectionClosed,
    ConnectionClosedOK,
    InvalidHandshake,
    InvalidMessage,
)

from app.core.mcp_adapter_utils import (
    FailedToolContent,
    InvalidToolArgumentsError,
    prepare_mcp_arguments,
)
from app.schemas.runtime_protocol import (
    RUNTIME_ERROR_EXECUTION_TIMEOUT,
    RUNTIME_ERROR_NOT_STARTED,
    RUNTIME_ERROR_REQUEST_REJECTED,
    RUNTIME_ERROR_SENSITIVE_PATH,
    RUNTIME_ERROR_TOOL_CONNECTION_LOST,
    RUNTIME_MAX_MESSAGE_BYTES,
    RUNTIME_SESSION_HEADER,
    RuntimeAckMessage,
    RuntimeCancelMessage,
    RuntimeErrorMessage,
    RuntimeHeartbeatMessage,
    RuntimeMessage,
    dump_runtime_message,
    parse_runtime_message,
)
from client_backend import __version__
from client_backend.core.config import client_settings
from client_backend.core.logging import get_logger
from client_backend.core.privileges import is_process_elevated
from client_backend.core.security import generate_device_identifier
from client_backend.schemas.mcp_config import MCPProfileScope
from client_backend.schemas.runtime import (
    DeviceInfo,
    DeviceRegistrationResult,
    RuntimeErrorContext,
    RuntimeState,
    RuntimeStatus,
    ToolDispatchRequest,
    ToolDispatchResult,
)
from client_backend.services.desktop_commander_policy import SensitivePathError
from client_backend.services.local_mcp_manager import (
    get_mcp_manager,
    resolve_current_mcp_scope,
    shutdown_mcp_manager,
)
from client_backend.services.local_skills_registry import (
    get_skills_registry,
    initialize_skills_registry,
)
from client_backend.services.server_api import (
    ServerAPIClient,
    ServerAPIError,
    ServerConnectionError,
    get_server_client,
)
from client_backend.services.skill_runtime.execution import SkillExecutionEngine
from client_backend.services.skill_runtime.manager import SkillRuntimeManager
from client_backend.services.skill_runtime.resources import (
    SkillResourceError,
    list_skill_resources,
    read_skill_resource,
)
from client_backend.services.skill_runtime.secrets import SkillSecretStore
from shared.runtime_results import cap_tool_result
from shared.skills.errors import INVALID_ARGUMENTS, SkillRuntimeError


def _make_tool_instance_id(
    device_id: str,
    session_id: str,
    qualified_tool_id: str,
    catalog_version: int,
    source_hash: str = "",
) -> str:
    """
    Compute the opaque tool capability identifier that the server will echo
    back in ToolDispatchRequest for sidecar-side validation.
    """
    composite = f"{device_id}:{session_id}:{qualified_tool_id}:{catalog_version}:{source_hash}"
    return hashlib.sha256(composite.encode()).hexdigest()[:16]


logger = get_logger(__name__)


class ClientExecutionTimeoutError(TimeoutError):
    """The complete client runtime operation exceeded its execution deadline."""


class ToolRequestRejectedError(ValueError):
    """The request no longer matches this session's catalog; nothing ran."""


class ToolRequestNotStartedError(TimeoutError):
    """The request's deadline passed while it waited for a slot; nothing ran."""


def _consume_task_exception(task: asyncio.Task[Any]) -> None:
    """Retrieve the terminal state of work abandoned after its deadline."""

    with suppress(asyncio.CancelledError):
        task.exception()


def _is_transient_connection_error(exc: Exception) -> bool:
    """An unavailable server or network must not permanently stop the bridge."""
    if isinstance(exc, (FileNotFoundError, PermissionError, IsADirectoryError, NotADirectoryError)):
        return False
    if isinstance(
        exc,
        (
            OSError,
            EOFError,
            httpx.NetworkError,
            httpx.TimeoutException,
            httpx.RemoteProtocolError,
            httpx.ProxyError,
            ServerConnectionError,
            ConnectionClosed,
        ),
    ):
        return True
    if isinstance(exc, InvalidMessage) and isinstance(exc.__cause__, (EOFError, OSError)):
        # Both legacy and modern websockets wrap an incomplete HTTP upgrade.
        return _is_transient_connection_error(exc.__cause__)
    if isinstance(exc, (ServerAPIError, InvalidHandshake)):
        # websockets >= 14 exposes the HTTP response; older versions expose
        # status_code directly on InvalidStatusCode.
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None) or getattr(exc, "status_code", None)
        return status_code in {408, 429} or (status_code is not None and 500 <= status_code < 600)
    return False


class RuntimeBridgeService:
    """Owns the device registration + runtime WebSocket lifecycle."""

    def __init__(
        self,
        server_client: ServerAPIClient | None = None,
        websocket_base_url: str | None = None,
        mcp_scope: MCPProfileScope | None = None,
    ):
        self._server_client = server_client or get_server_client()
        self._websocket_base_url = websocket_base_url
        self._device_identifier = generate_device_identifier()
        self._mcp_scope = mcp_scope
        self._runtime_task: asyncio.Task | None = None
        self._heartbeat_task: asyncio.Task | None = None
        self._stop_requested = False
        self._connected_event = asyncio.Event()
        self._heartbeat_ack_event = asyncio.Event()
        self._send_lock = asyncio.Lock()
        # Catalog publication is not idempotent: it bumps the mirrored tool
        # catalog version and rebuilds the validation cache. Two overlapping
        # refreshes could interleave those steps and leave the cache describing
        # one catalog while the server holds another, which fails later dispatch
        # validation for tools that are genuinely present.
        self._catalog_refresh_lock = asyncio.Lock()
        self._websocket = None
        self._device_id: str | None = None
        self._session_id: str | None = None
        self._tool_catalog_version: int = 0  # Mirrors server-side catalog version counter
        # Last synced catalog keyed by qualified_id for validation
        self._current_tool_catalog: dict[str, dict] = {}
        # Each tool request runs in its own task, keyed by request id so a
        # cancel from the server can reach it.
        self._inflight_requests: dict[str, asyncio.Task[None]] = {}
        self._tool_slots = asyncio.Semaphore(client_settings.max_concurrent_tool_calls)
        self._state = RuntimeState(
            status=RuntimeStatus.DISCONNECTED,
            device_info=self.get_device_info(),
            server_url=self._server_client.base_url,
            connected_at=None,
            last_heartbeat=None,
            session_id=None,
            error_message=None,
        )

    def get_device_info(self) -> DeviceInfo:
        """Return local device metadata used for registration and status."""
        return DeviceInfo(
            device_id=self._device_id,
            device_identifier=self._device_identifier,
            device_name=client_settings.device_name,
            platform=platform.system().lower(),
            app_version=__version__,
            runtime_version=__version__,
        )

    def get_device_identifier(self) -> str:
        """Return the stable local installation identifier."""
        return self._device_identifier

    def get_registered_device_id(self) -> str | None:
        """Return the server-assigned device UUID when connected/registered."""
        return self._device_id

    def get_runtime_state(self) -> RuntimeState:
        """Return a copy-safe snapshot of runtime state."""
        return self._state.model_copy(deep=True)

    def is_connected(self) -> bool:
        return self._state.status == RuntimeStatus.CONNECTED and self._websocket is not None

    async def start(
        self,
        *,
        wait_for_connection: bool = True,
        timeout_seconds: int | None = None,
    ) -> bool:
        """
        Start the runtime bridge in the background.

        Returns True once the first connection succeeds when `wait_for_connection` is enabled.
        """
        if not self._server_client.is_authenticated():
            self._set_state(
                status=RuntimeStatus.DISCONNECTED,
                device_info=self.get_device_info(),
                error_message="Server authentication required before starting runtime bridge.",
            )
            return False

        if is_process_elevated() and not client_settings.allow_elevated_runtime:
            # Registering would let the server dispatch commands that run as
            # administrator. The tools stay offline until the sidecar is
            # restarted without elevation, or the user explicitly opts in.
            message = (
                "The client is running as administrator, so local tools are not offered. "
                "Restart it without administrator rights, or set "
                "CLIENT_ALLOW_ELEVATED_RUNTIME=true to accept that every command runs "
                "with administrator rights."
            )
            logger.error(message)
            self._set_state(
                status=RuntimeStatus.ERROR,
                device_info=self.get_device_info(),
                error_message=message,
            )
            return False

        if self._runtime_task and not self._runtime_task.done():
            if not self.is_connected():
                self._connected_event.clear()
            if not wait_for_connection:
                return True
            return await self._wait_for_initial_connection(timeout_seconds)

        self._stop_requested = False
        self._connected_event = asyncio.Event()
        self._runtime_task = asyncio.create_task(self._run_forever())

        if not wait_for_connection:
            return True

        return await self._wait_for_initial_connection(timeout_seconds)

    async def stop(self) -> None:
        """Stop the runtime bridge and close all local runtime resources."""
        self._stop_requested = True
        self._connected_event.clear()
        device_id = self._device_id

        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            await asyncio.gather(self._heartbeat_task, return_exceptions=True)
            self._heartbeat_task = None

        if self._websocket is not None:
            with suppress(Exception):
                await self._websocket.close()
            self._websocket = None

        if self._runtime_task:
            self._runtime_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._runtime_task
            self._runtime_task = None

        if device_id and self._server_client.is_authenticated():
            await self._wait_for_server_disconnect(device_id)

        if self._mcp_scope is not None:
            await shutdown_mcp_manager(self._mcp_scope)

        self._device_id = None
        self._session_id = None
        self._set_state(
            status=RuntimeStatus.DISCONNECTED,
            device_info=self.get_device_info(),
            connected_at=None,
            last_heartbeat=None,
            session_id=None,
            error_message=None,
        )

    async def refresh_catalogs(self) -> None:
        """Resync tool and skill catalogs to the server for the current runtime session.

        Serialized: concurrent callers (a skill install and a reload arriving
        together) publish one after the other rather than interleaving the
        version bump and the cache rebuild below.
        """
        if not self._device_id:
            return
        async with self._catalog_refresh_lock:
            await self._refresh_catalogs_locked()

    async def _refresh_catalogs_locked(self) -> None:
        tool_catalog = await self._build_tool_catalog()
        skill_catalog = get_skills_registry().get_skill_catalog(include_content=False)

        tool_sync = await self._server_client.update_device_tool_catalog(
            device_id=self._device_id,
            catalog=tool_catalog,
        )
        self._tool_catalog_version += 1  # Mirror server-side increment
        # Cache catalog by qualified_id for fast validation in _validate_tool_request
        self._current_tool_catalog = {
            entry["qualified_id"]: entry
            for entry in tool_catalog.get("tools", [])
            if entry.get("qualified_id")
        }
        skill_sync = await self._server_client.update_device_skill_catalog(
            device_id=self._device_id,
            catalog=skill_catalog,
        )
        logger.debug(
            "Runtime catalogs synced for device %s (tools=%s, skills=%s)",
            self._device_id,
            tool_sync.tool_count,
            skill_sync.skill_count,
        )

    async def _wait_for_initial_connection(self, timeout_seconds: int | None = None) -> bool:
        timeout_value = timeout_seconds or client_settings.server_api_timeout_seconds
        try:
            await asyncio.wait_for(self._connected_event.wait(), timeout=timeout_value)
            return True
        except TimeoutError:
            logger.warning("Timed out waiting for initial runtime bridge connection")
            return False

    def _set_state(self, **changes: Any) -> None:
        payload = self._state.model_dump()
        payload.update(changes)
        self._state = RuntimeState(**payload)

    @staticmethod
    def _build_runtime_error_context(
        exc: Exception,
        *,
        detail: dict[str, Any] | None = None,
    ) -> RuntimeErrorContext:
        if isinstance(exc, ClientExecutionTimeoutError):
            return RuntimeErrorContext(
                message="Client runtime operation timed out.",
                code=RUNTIME_ERROR_EXECUTION_TIMEOUT,
                detail=detail or None,
            )

        if isinstance(exc, ToolRequestRejectedError):
            return RuntimeErrorContext(
                message=str(exc),
                code=RUNTIME_ERROR_REQUEST_REJECTED,
                detail=detail or None,
            )

        if isinstance(exc, ToolRequestNotStartedError):
            return RuntimeErrorContext(
                message="The device was busy until the request's deadline; it did not run.",
                code=RUNTIME_ERROR_NOT_STARTED,
                detail=detail or None,
            )

        if isinstance(exc, InvalidToolArgumentsError):
            return RuntimeErrorContext(
                message=str(exc),
                code=INVALID_ARGUMENTS,
                detail=detail or None,
            )

        if isinstance(exc, SensitivePathError):
            return RuntimeErrorContext(
                message=str(exc),
                code=RUNTIME_ERROR_SENSITIVE_PATH,
                detail=detail or None,
            )

        if isinstance(exc, McpError) and exc.error.code == CONNECTION_CLOSED:
            return RuntimeErrorContext(
                message="The tool's server exited while running the call; it may have run.",
                code=RUNTIME_ERROR_TOOL_CONNECTION_LOST,
                detail=detail or None,
            )

        if isinstance(exc, SkillRuntimeError):
            merged_detail = dict(detail or {})
            if exc.repair is not None:
                merged_detail["repair"] = exc.repair
            # The wire payload repeats this message in error and error_context.
            # Reserve the remaining third for metadata and JSON framing.
            message, truncated = cap_tool_result(
                exc.message, max_text_bytes=RUNTIME_MAX_MESSAGE_BYTES // 3, max_media_bytes=0
            )
            if truncated:
                merged_detail["truncated"] = True
            return RuntimeErrorContext(
                message=message,
                code=exc.code,
                detail=merged_detail or None,
            )

        return RuntimeErrorContext(
            message=str(exc),
            code=exc.__class__.__name__,
            detail=detail or None,
        )

    @staticmethod
    def _runtime_error_context_from_message(message: RuntimeErrorMessage) -> RuntimeErrorContext:
        if message.error_context is not None:
            return message.error_context

        return RuntimeErrorContext(
            message=message.message,
            code=message.code,
        )

    async def _run_forever(self) -> None:
        attempts = 0
        last_outage: type[Exception] | None = None

        while not self._stop_requested:
            try:
                await self._initialize_local_runtime()
                registration = await self._register_device()
                self._device_id = registration.device_id
                self._session_id = registration.session_id
                self._tool_catalog_version = 0  # Reset on new session
                self._current_tool_catalog = {}

                self._set_state(
                    status=RuntimeStatus.CONNECTING,
                    device_info=self.get_device_info(),
                    session_id=self._session_id,
                    error_message=None,
                )

                await self._connect_and_serve()
                attempts = 0
                last_outage = None

            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Sleep and server/network recovery can outlast any finite
                # retry budget. Keep retrying those failures until stopped;
                # reserve the limit for persistent auth/configuration errors.
                transient = _is_transient_connection_error(exc)
                was_connected = self._state.status == RuntimeStatus.CONNECTED
                if was_connected or transient:
                    attempts = 0
                else:
                    attempts += 1

                if self._stop_requested:
                    break

                if not transient:
                    last_outage = None
                    logger.exception("Runtime bridge loop error: %s", exc)
                elif isinstance(exc, ConnectionClosedOK):
                    logger.info("Runtime bridge WebSocket closed: %s", exc)
                elif was_connected or last_outage is not type(exc):
                    logger.warning(
                        "Runtime bridge reconnecting after %s: %s", type(exc).__name__, exc
                    )
                    last_outage = type(exc)
                else:
                    logger.debug("Runtime bridge still reconnecting: %s", exc)

                if attempts >= client_settings.max_reconnect_attempts:
                    self._set_state(
                        status=RuntimeStatus.ERROR,
                        error_message=str(exc),
                    )
                    return

                self._set_state(
                    status=RuntimeStatus.RECONNECTING,
                    error_message=str(exc),
                )
                await asyncio.sleep(client_settings.reconnect_delay_seconds)

    async def _initialize_local_runtime(self) -> None:
        with suppress(Exception):
            await self._get_mcp_manager().initialize()
        await initialize_skills_registry()

    async def _wait_for_server_disconnect(self, device_id: str) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 5.0

        while loop.time() < deadline:
            try:
                payload = await self._server_client.list_connected_devices()
            except Exception as exc:
                logger.debug("Runtime bridge disconnect verification failed: %s", exc)
                return

            if isinstance(payload, dict) and isinstance(payload.get("data"), dict):
                payload = payload["data"]

            connected_devices = (
                payload.get("connected_devices", []) if isinstance(payload, dict) else []
            )
            if all(str(item.get("device_id") or "") != device_id for item in connected_devices):
                return

            await asyncio.sleep(0.2)

    async def _register_device(self) -> DeviceRegistrationResult:
        capabilities = {
            "local_mcp": True,
            "local_skills": True,
        }
        info = self.get_device_info()
        return await self._server_client.register_device(
            device_identifier=info.device_identifier,
            display_name=info.device_name,
            platform=info.platform,
            app_version=info.app_version,
            runtime_version=info.runtime_version,
            capabilities=capabilities,
        )

    async def _sync_initial_catalogs_and_mark_ready(self) -> None:
        """Publish readiness only after both device catalogs are durable upstream."""
        self._connected_event.clear()
        await self.refresh_catalogs()
        self._connected_event.set()

    async def _connect_and_serve(self) -> None:
        try:
            from websockets import connect as websocket_connect
        except ImportError as exc:
            raise RuntimeError(
                "The 'websockets' package is required for the client runtime bridge."
            ) from exc

        websocket_url = (
            self._build_websocket_url()
            if self._websocket_base_url
            else self._server_client.build_runtime_websocket_url(device_id=self._device_id or "")
        )

        connection = websocket_connect(
            websocket_url,
            additional_headers={RUNTIME_SESSION_HEADER: self._session_id or ""},
            max_size=RUNTIME_MAX_MESSAGE_BYTES,
        )
        async with connection as websocket:
            self._websocket = websocket
            connection_tasks: list[asyncio.Task] = []
            try:
                raw_message = await asyncio.wait_for(
                    websocket.recv(),
                    timeout=client_settings.server_api_timeout_seconds,
                )
                message = self._decode_runtime_message(raw_message)
                if not isinstance(message, RuntimeAckMessage):
                    raise RuntimeError(
                        f"Unexpected runtime handshake message: {dump_runtime_message(message)}"
                    )

                await self._sync_initial_catalogs_and_mark_ready()
                now = datetime.now(UTC)
                self._set_state(
                    status=RuntimeStatus.CONNECTED,
                    connected_at=now,
                    last_heartbeat=now,
                    session_id=self._session_id,
                    error_message=None,
                )

                self._heartbeat_ack_event.clear()
                self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
                connection_tasks = [
                    self._heartbeat_task,
                    asyncio.create_task(self._receive_loop()),
                ]
                # Either direction failing must end the whole connection. A
                # detached heartbeat task can fail while recv waits forever.
                done, _ = await asyncio.wait(connection_tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                self._connected_event.clear()
                self._websocket = None
                for task in connection_tasks:
                    task.cancel()
                await asyncio.gather(*connection_tasks, return_exceptions=True)
                self._heartbeat_task = None
                # The server has already failed these requests as disconnected,
                # and their replies have no connection to travel on.
                await self._cancel_inflight_requests()

    def _build_websocket_url(self) -> str:
        base = self._websocket_base_url.rstrip("/")
        return f"{base}/device-runtime/{self._device_id}/connect"

    async def _heartbeat_loop(self) -> None:
        while not self._stop_requested and self._websocket is not None:
            await asyncio.sleep(client_settings.heartbeat_interval_seconds)
            self._heartbeat_ack_event.clear()
            try:
                async with asyncio.timeout(client_settings.heartbeat_interval_seconds):
                    await self._send_runtime_message(RuntimeHeartbeatMessage())
                    await self._heartbeat_ack_event.wait()
            except TimeoutError as exc:
                raise TimeoutError("Runtime heartbeat was not acknowledged; reconnecting.") from exc

    async def _receive_loop(self) -> None:
        while not self._stop_requested and self._websocket is not None:
            raw_message = await self._websocket.recv()
            try:
                message = self._decode_runtime_message(raw_message)
            except Exception as exc:
                logger.warning("Runtime bridge received invalid WebSocket message: %s", exc)
                continue
            await self._handle_server_message(message)

    async def _handle_server_message(self, message: RuntimeMessage) -> None:
        if isinstance(message, ToolDispatchRequest):
            self._start_tool_request(message)
            return

        if isinstance(message, RuntimeCancelMessage):
            self._cancel_tool_request(message.request_id)
            return

        if isinstance(message, RuntimeAckMessage):
            if message.message_id is None:
                self._heartbeat_ack_event.set()
                self._set_state(last_heartbeat=datetime.now(UTC))
            return

        if isinstance(message, RuntimeHeartbeatMessage):
            self._set_state(last_heartbeat=datetime.now(UTC))
            return

        if isinstance(message, RuntimeErrorMessage):
            error_context = self._runtime_error_context_from_message(message)
            self._set_state(error_message=error_context.message)
            logger.error(
                "Runtime bridge received server error (code=%s, detail=%s): %s",
                error_context.code,
                error_context.detail,
                error_context.message,
            )
            return

        logger.warning(
            "Runtime bridge received unsupported message: %s",
            message.type,
        )

    def _validate_tool_request(self, request: ToolDispatchRequest) -> str | None:
        """
        Validate an incoming tool request against current advertised capability record.

        Returns an error string if invalid, None if acceptable.
        """
        # Validate session_id if provided
        if request.expected_session_id and request.expected_session_id != self._session_id:
            return (
                f"Session mismatch: server expects session_id={request.expected_session_id!r} "
                f"but current session is {self._session_id!r}. "
                "The sidecar has reconnected; retry from the active session."
            )

        # Validate catalog version if provided
        if (
            request.expected_catalog_version is not None
            and request.expected_catalog_version != self._tool_catalog_version
        ):
            return (
                "Catalog version mismatch: server expects "
                f"version={request.expected_catalog_version} "
                f"but current version is {self._tool_catalog_version}. "
                "The tool catalog has changed; re-sync and retry."
            )

        qualified_id = request.qualified_tool_id
        if qualified_id == "client_skill::activate":
            if request.tool_name and request.tool_name != "activate_skill":
                return (
                    f"Tool name mismatch: request.tool_name={request.tool_name!r} "
                    "does not match reserved client skill activation request."
                )
            return None

        if qualified_id == "client_skill::read_resource":
            if request.tool_name and request.tool_name != "read_skill_resource":
                return (
                    f"Tool name mismatch: request.tool_name={request.tool_name!r} "
                    "does not match reserved client skill resource request."
                )
            return None

        if qualified_id.startswith("skill::") and (
            not request.expected_session_id
            or request.expected_catalog_version is None
            or not request.tool_instance_id
        ):
            return (
                "Skill command binding is incomplete: session, catalog version, "
                "and tool instance are all required. Search the active device "
                "catalog again and retry."
            )

        catalog_entry = self._current_tool_catalog.get(qualified_id)

        if catalog_entry is None:
            return (
                f"Unknown tool: qualified_tool_id={qualified_id!r} is not in the "
                "current tool catalog. "
                "The tool may have been removed; re-sync and retry."
            )

        # Validate tool_instance_id if both sides provided it
        if (
            request.tool_instance_id
            and catalog_entry.get("tool_instance_id")
            and request.tool_instance_id != catalog_entry["tool_instance_id"]
        ):
            return (
                f"tool_instance_id mismatch for {qualified_id!r}: "
                f"server sent {request.tool_instance_id!r} "
                f"but catalog has {catalog_entry['tool_instance_id']!r}. "
                "The catalog has been updated; re-sync and retry."
            )

        # Validate tool_name matches catalog record
        catalog_name = catalog_entry.get("name")
        if catalog_name and catalog_name != request.tool_name:
            return (
                f"Tool name mismatch: request.tool_name={request.tool_name!r} "
                f"does not match catalog name={catalog_name!r} for {qualified_id!r}."
            )

        return None

    def _start_tool_request(self, request: ToolDispatchRequest) -> None:
        """Run one request in its own task.

        Awaiting it inline would hold up every later message behind a slow
        command -- including other requests, whose server deadlines keep
        running, and a cancel for the very command that is running.
        """
        task = asyncio.create_task(
            self._handle_tool_request(request),
            name=f"tool-request:{request.request_id}",
        )
        self._inflight_requests[request.request_id] = task
        task.add_done_callback(
            lambda done, request_id=request.request_id: self._forget_request(request_id, done)
        )

    def _forget_request(self, request_id: str, task: asyncio.Task[None]) -> None:
        if self._inflight_requests.get(request_id) is task:
            del self._inflight_requests[request_id]
        if not task.cancelled() and task.exception() is not None:
            logger.warning(
                "Tool request %s could not report its result: %s",
                request_id,
                task.exception(),
            )

    def _cancel_tool_request(self, request_id: str) -> None:
        task = self._inflight_requests.get(request_id)
        if task is not None:
            task.cancel()

    async def _cancel_inflight_requests(self) -> None:
        tasks = list(self._inflight_requests.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _handle_tool_request(self, request: ToolDispatchRequest) -> None:
        """Run one request and reply, unless the server cancelled it.

        A cancelled request gets no reply: the server stopped waiting before it
        sent the cancel.
        """
        started_at = datetime.now(UTC)
        # The budget runs from arrival, not from the start of execution: time
        # spent waiting for a slot is time the server is already counting.
        deadline = asyncio.get_running_loop().time() + float(request.timeout_seconds)

        try:
            result = await self._run_before_deadline(request, deadline)
            tool_failed = isinstance(result, FailedToolContent)
            result, truncated = cap_tool_result(
                result,
                max_text_bytes=request.max_result_text_bytes,
                max_media_bytes=request.max_result_media_bytes,
            )
            duration_ms = int((datetime.now(UTC) - started_at).total_seconds() * 1000)
            payload = ToolDispatchResult(
                request_id=request.request_id,
                success=True,
                result=result,
                execution_time_ms=duration_ms,
                truncated=truncated,
                tool_failed=tool_failed,
            )
        except Exception as exc:
            duration_ms = int((datetime.now(UTC) - started_at).total_seconds() * 1000)
            error_context = self._build_runtime_error_context(
                exc,
                detail={
                    "request_id": request.request_id,
                    "tool_name": request.tool_name,
                    "qualified_tool_id": request.qualified_tool_id,
                },
            )
            payload = ToolDispatchResult(
                request_id=request.request_id,
                success=False,
                error=error_context.message,
                error_context=error_context,
                execution_time_ms=duration_ms,
            )

        await self._send_runtime_message(payload)

    async def _run_before_deadline(self, request: ToolDispatchRequest, deadline: float) -> Any:
        validation_error = self._validate_tool_request(request)
        if validation_error:
            raise ToolRequestRejectedError(f"Tool request rejected: {validation_error}")

        loop = asyncio.get_running_loop()
        try:
            await asyncio.wait_for(self._tool_slots.acquire(), timeout=deadline - loop.time())
        except TimeoutError:
            raise ToolRequestNotStartedError(request.request_id) from None
        try:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise ToolRequestNotStartedError(request.request_id)
            return await self._execute_within(request, remaining)
        finally:
            self._tool_slots.release()

    async def _execute_within(self, request: ToolDispatchRequest, seconds: float) -> Any:
        task = asyncio.create_task(self._execute_tool_request(request))
        try:
            done, _ = await asyncio.wait({task}, timeout=seconds)
        except asyncio.CancelledError:
            task.cancel()
            task.add_done_callback(_consume_task_exception)
            raise
        if not done:
            task.cancel()
            task.add_done_callback(_consume_task_exception)
            raise ClientExecutionTimeoutError(
                f"Client runtime execution exceeded {request.timeout_seconds}s"
            )
        return task.result()

    async def _execute_tool_request(self, request: ToolDispatchRequest) -> Any:
        qualified_tool_id = request.qualified_tool_id
        arguments = request.arguments
        timeout_seconds = float(
            request.timeout_seconds or client_settings.tool_call_timeout_seconds
        )

        if qualified_tool_id == "client_skill::activate":
            return await self._execute_client_skill_request(arguments=arguments)

        if qualified_tool_id == "client_skill::read_resource":
            return await self._execute_client_skill_resource_request(arguments=arguments)

        if qualified_tool_id.startswith("skill::"):
            return await self._execute_skill_capability(
                qualified_tool_id, arguments, timeout_seconds, request.mutation_approved
            )

        # The server checked them too, but against the schema it was sent. This is
        # the schema the tool has now.
        schema = self._current_tool_catalog.get(qualified_tool_id, {}).get("input_schema")
        if isinstance(schema, dict):
            arguments = prepare_mcp_arguments(schema, arguments)
        return await self._get_mcp_manager().call_tool(
            qualified_tool_id=qualified_tool_id,
            arguments=arguments,
            timeout=timeout_seconds,
        )

    async def _execute_skill_capability(
        self,
        qualified_tool_id: str,
        arguments: dict[str, Any],
        timeout_seconds: float,
        mutation_approved: bool = False,
    ) -> Any:
        context = {
            "device_id": self._device_id,
            "session_id": self._session_id,
            "timeout_seconds": timeout_seconds,
            "mutation_approved": mutation_approved,
        }
        # The engine independently requires this exact approval bit before it
        # resolves secrets or starts the skill-owned process.
        engine = SkillExecutionEngine()
        envelope = await engine.execute(qualified_tool_id, arguments, context)

        if not envelope.get("ok"):
            error = envelope.get("error") or {}
            raise SkillRuntimeError(
                error.get("code") or "RUNTIME_ERROR",
                error.get("message") or "skill execution failed",
                error.get("repair"),
            )

        return envelope.get("result")

    async def _execute_client_skill_request(
        self,
        *,
        arguments: dict[str, Any],
    ) -> Any:
        skill_name = str(arguments.get("skill_name") or "").strip()
        if not skill_name:
            raise ValueError("skill_name is required")

        skill = get_skills_registry().get_skill(skill_name)
        if skill is None:
            raise ValueError(f"Skill '{skill_name}' not found on this device.")
        if not skill.enabled:
            raise ValueError(f"Skill '{skill_name}' is disabled on this device.")

        readiness = SkillRuntimeManager().evaluate_readiness(skill)
        if readiness.status == "ready":
            command = readiness.commands[0]
            secret_names = SkillSecretStore().list_for_skill(skill.name)
            runtime_footer = (
                f"Runtime status: ready\n"
                f"Command binding: `skill::{skill.name}::run_skill_command`.\n"
                "The activation service appends the exact model-callable tool name; "
                "use that exposed name, not this internal binding id.\n"
                f"The argv array must start with the owned command, for example: "
                f'argv: ["{command}", "<arg>", "..."].\n'
                "Do not use Desktop Commander or search for another shell executor "
                "for this skill's commands.\n"
                f"Configured secret bindings: {', '.join(secret_names) or 'none'}. "
                "Secret bindings are injected into the command environment "
                "automatically at execution; you cannot set environment variables "
                "yourself.\n"
                "If a command fails because a credential or environment variable is "
                "missing, ask the user to add that secret binding in this skill's "
                "secret settings, then rerun the command. Do not pass secret values "
                "as command arguments, set them through another tool, or repeat "
                "them in conversation."
            )
        elif readiness.status == "not_ready":
            runtime_footer = (
                f"Runtime status: {readiness.setup_status}\n"
                f"Repair hints: {json.dumps(readiness.repair_hints)}\n"
                "Do not guess npx, pip, or another package-manager command. "
                "Ask the user to approve this skill's local setup."
            )
        else:
            runtime_footer = (
                "Runtime status: instruction_only\n"
                "This skill has no bundled command. Follow its instructions without "
                "inventing an executable."
            )

        return (
            f"── Skill: {skill.name} ──\n\n{skill.content}\n\n"
            f"── Device-local skill runtime ──\n{runtime_footer}\n"
            f"{self._describe_skill_resources(skill)}\n"
            f"── End Skill: {skill.name} ──"
        )

    @staticmethod
    def _describe_skill_resources(skill: Any) -> str:
        """List the skill's companion files so the model knows what it may read.

        Skills in the current convention keep SKILL.md short and point at
        supporting documents for the parts that only sometimes apply. Those files
        are dead weight unless the model is told they exist, so activation
        advertises them by exact relative path and ``read_skill_resource`` fetches
        one on demand -- rather than inlining every one of them into every
        activation, which is what the convention exists to avoid.
        """
        listing = list_skill_resources(
            skill.bundle_root,
            source_hash=str(getattr(skill, "source_hash", "") or ""),
        )
        others = [path for path in listing.paths if not path.endswith("SKILL.md")]
        if not others:
            return ""

        shown = "\n".join(f"  - {path}" for path in others)
        suffix = "\n  (list truncated)" if listing.truncated else ""
        return (
            "\nBundled files you can read with `read_skill_resource`, by exact "
            f"relative path:\n{shown}{suffix}\n"
            "Read one only when this skill's instructions call for it.\n"
        )

    async def _execute_client_skill_resource_request(
        self,
        *,
        arguments: dict[str, Any],
    ) -> Any:
        """Return one companion file from an enabled skill's own bundle."""
        skill_name = str(arguments.get("skill_name") or "").strip()
        resource_path = str(arguments.get("resource_path") or "").strip()
        if not skill_name:
            raise ValueError("skill_name is required")

        skill = get_skills_registry().get_skill(skill_name)
        if skill is None:
            raise ValueError(f"Skill '{skill_name}' not found on this device.")
        if not skill.enabled:
            raise ValueError(f"Skill '{skill_name}' is disabled on this device.")

        try:
            return read_skill_resource(skill.bundle_root, resource_path)
        except SkillResourceError as exc:
            raise InvalidToolArgumentsError(f"resource_path: {exc.message}") from exc

    async def _build_tool_catalog(self) -> dict[str, Any]:
        mcp_catalog = self._get_mcp_manager().get_tool_catalog()
        raw_tools = mcp_catalog.get("tools", []) if isinstance(mcp_catalog, dict) else []
        tools = [dict(entry) for entry in raw_tools if isinstance(entry, dict)]

        tools.extend(self._collect_skill_capability_tools())

        # Embed tool_instance_id in each entry using the NEXT catalog_version
        # (server increments catalog_version on receive, so use version+1)
        device_id = self._device_id or ""
        session_id = self._session_id or ""
        next_catalog_version = self._tool_catalog_version + 1
        for entry in tools:
            qid = entry.get("qualified_id", "")
            if qid:
                entry["tool_instance_id"] = _make_tool_instance_id(
                    device_id,
                    session_id,
                    qid,
                    next_catalog_version,
                    str(entry.get("source_hash") or ""),
                )

        return {
            "tools": tools,
            "generated_at": datetime.now(UTC).isoformat(),
            "tool_count": len(tools),
            "mcp_server_count": mcp_catalog.get("server_count", 0),
            "active_servers": mcp_catalog.get("active_servers", []),
        }

    def _get_mcp_manager(self):
        """Resolve and retain one account/installation scope for this bridge."""

        if self._mcp_scope is None:
            resolved = resolve_current_mcp_scope()
            if resolved.device_identifier != self._device_identifier:
                raise RuntimeError("Runtime and MCP device identifiers do not match")
            self._mcp_scope = resolved
        return get_mcp_manager(self._mcp_scope)

    @staticmethod
    def _collect_skill_capability_tools() -> list[dict[str, Any]]:
        """Build the single fixed command entry for every ready skill.

        A skill-runtime hiccup must never break MCP tool catalog sync.
        """
        try:
            skill_manager = SkillRuntimeManager()
            skill_tools: list[dict[str, Any]] = []
            for skill in get_skills_registry().get_enabled_skills():
                readiness = skill_manager.evaluate_readiness(skill)
                if readiness.status != "ready":
                    continue
                skill_tools.extend(skill_manager.capability_catalog_entries(skill, readiness))
            return skill_tools
        except Exception:
            # Swallow-and-continue so a skill-runtime hiccup never breaks MCP
            # tool sync; log with a traceback so a real bug here is still
            # debuggable rather than reduced to a one-line message.
            logger.exception("Failed to collect skill capability tools for catalog sync")
            return []

    async def _send_runtime_message(self, message: RuntimeMessage) -> None:
        await self._send_json(dump_runtime_message(message))

    async def _send_json(self, payload: dict[str, Any]) -> None:
        if self._websocket is None:
            raise RuntimeError("Runtime WebSocket is not connected")

        async with self._send_lock:
            await self._websocket.send(json.dumps(payload))

    @staticmethod
    def _decode_message(raw_message: Any) -> dict[str, Any]:
        if isinstance(raw_message, bytes):
            raw_message = raw_message.decode("utf-8")
        if isinstance(raw_message, str):
            return json.loads(raw_message)
        if isinstance(raw_message, dict):
            return raw_message
        raise ValueError(f"Unsupported WebSocket message payload: {type(raw_message)!r}")

    @classmethod
    def _decode_runtime_message(cls, raw_message: Any) -> RuntimeMessage:
        return parse_runtime_message(cls._decode_message(raw_message))


_runtime_bridge: RuntimeBridgeService | None = None


def get_runtime_bridge() -> RuntimeBridgeService:
    """Get the global runtime bridge singleton."""
    global _runtime_bridge
    if _runtime_bridge is None:
        _runtime_bridge = RuntimeBridgeService()
    return _runtime_bridge
