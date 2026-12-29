"""
WebSocket endpoint and runtime gateway for device connections.

Handles the persistent WebSocket connection between server and client devices
for tool dispatch and runtime events.
"""

import asyncio
import contextlib
import json
import logging
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query, WebSocket, WebSocketDisconnect, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.auth import get_current_user
from app.core.config import settings
from app.database.session import get_db
from app.models.user import User
from app.schemas.runtime_protocol import (
    RUNTIME_ERROR_DEVICE_DISCONNECTED,
    RUNTIME_MESSAGE_ERROR,
    RUNTIME_MESSAGE_HEARTBEAT,
    RUNTIME_MESSAGE_TOOL_RESULT,
    RUNTIME_SESSION_HEADER,
    RuntimeAckMessage,
    RuntimeErrorContext,
    ToolDispatchRequest,
    ToolDispatchResult,
)
from app.services.client_device_service import ClientDeviceService, DeviceSession
from app.services.client_runtime_store import get_client_runtime_store

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/device-runtime", tags=["device-runtime"])


class WebSocketMessage:
    """Message types the gateway reads from a device, and the ack it sends back."""

    TYPE_TOOL_RESULT = RUNTIME_MESSAGE_TOOL_RESULT
    TYPE_HEARTBEAT = RUNTIME_MESSAGE_HEARTBEAT
    TYPE_ERROR = RUNTIME_MESSAGE_ERROR

    @staticmethod
    def ack(message_id: str | None = None) -> dict:
        return RuntimeAckMessage(message_id=message_id).model_dump(mode="json")


class DeviceRuntimeGateway:
    """
    Gateway for managing device runtime WebSocket connections.

    Handles bidirectional communication for tool dispatch and results.
    """

    def __init__(
        self,
        websocket: WebSocket,
        device_id: UUID,
        session: DeviceSession,
        service: ClientDeviceService,
    ):
        self.websocket = websocket
        self.device_id = device_id
        self.session = session
        self.service = service
        self._running = False
        self._send_lock = asyncio.Lock()
        self._dispatch_task: asyncio.Task | None = None

    async def send_message(self, message: dict) -> None:
        async with self._send_lock:
            try:
                await self.websocket.send_json(message)
            except Exception as e:
                logger.error(f"Failed to send message to device {self.device_id}: {e}")
                raise

    async def receive_message(self) -> dict | None:
        """Return the next device message, or None once the socket is unusable."""
        try:
            data = await self.websocket.receive_text()
            return json.loads(data)
        except WebSocketDisconnect:
            logger.info(f"Device {self.device_id} disconnected")
            return None
        except Exception as e:
            logger.error(f"Error receiving message from device {self.device_id}: {e}")
            return None

    async def handle_connection(self) -> None:
        """
        Main connection handler loop.

        Processes incoming messages and manages the connection lifecycle.
        """
        self._running = True
        logger.info(f"Device runtime connection established: {self.device_id}")

        # Send initial ack
        await self.send_message(WebSocketMessage.ack())
        self._dispatch_task = asyncio.create_task(self._dispatch_requests_loop())

        try:
            while self._running:
                message = await self.receive_message()
                if message is None:
                    break

                msg_type = message.get("type")

                if msg_type == WebSocketMessage.TYPE_HEARTBEAT:
                    await self._handle_heartbeat(message)
                elif msg_type == WebSocketMessage.TYPE_TOOL_RESULT:
                    await self._handle_tool_result(message)
                elif msg_type == WebSocketMessage.TYPE_ERROR:
                    await self._handle_error(message)
                else:
                    logger.warning(f"Unknown message type from device {self.device_id}: {msg_type}")

        except Exception as e:
            logger.error(f"Error in device runtime connection {self.device_id}: {e}")
        finally:
            if self._dispatch_task is not None:
                self._dispatch_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._dispatch_task
                self._dispatch_task = None
            await self._cleanup()

    async def _handle_heartbeat(self, message: dict) -> None:
        if not await self.service.update_heartbeat(self.device_id):
            # A socket can outlive its runtime-store record after sleep, expiry,
            # or a store restart. An ack would strand the client in a connected
            # state with no catalogs. Closing starts its registration/sync loop.
            logger.info(
                "Device %s runtime session is no longer active; reconnecting", self.device_id
            )
            self._running = False
            await self.websocket.close(
                code=status.WS_1012_SERVICE_RESTART,
                reason="Runtime session expired; register and reconnect.",
            )
            return
        await self.send_message(WebSocketMessage.ack())

    async def _handle_tool_result(self, message: dict) -> None:
        try:
            payload = ToolDispatchResult.model_validate(message)
        except Exception as exc:
            logger.warning(
                "Invalid tool result payload from device %s: %s",
                self.device_id,
                exc,
            )
            return

        request_id = payload.request_id
        if not request_id:
            logger.warning(f"Tool result missing request_id from device {self.device_id}")
            return

        accepted = await get_client_runtime_store().publish_result(
            payload, device_id=self.device_id
        )
        if not accepted:
            logger.warning(
                "Refused tool result %s from device %s: the request was not dispatched to it",
                request_id,
                self.device_id,
            )
            return

        await self.send_message(WebSocketMessage.ack(request_id))

    async def _handle_error(self, message: dict) -> None:
        logger.error(f"Device {self.device_id} error: {message.get('message')}")

    async def _cleanup(self) -> None:
        self._running = False
        await self.service.end_session(
            self.device_id,
            reason="Client runtime disconnected before completing the request.",
        )
        logger.info(f"Device runtime connection closed: {self.device_id}")

    async def _dispatch_requests_loop(self) -> None:
        """Bridge queued runtime requests from the shared store to this WebSocket."""
        store = get_client_runtime_store()

        while self._running:
            try:
                request = await store.get_next_request(self.device_id, timeout_seconds=1)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Failed pulling queued runtime request for device %s: %s",
                    self.device_id,
                    exc,
                )
                await asyncio.sleep(1)
                continue

            if request is None:
                continue

            try:
                await self.send_message(request.model_dump(mode="json"))
            except Exception as exc:
                logger.error(
                    "Failed forwarding queued runtime %s %s to device %s: %s",
                    request.type,
                    request.request_id,
                    self.device_id,
                    exc,
                )
                if not isinstance(request, ToolDispatchRequest):
                    # Nobody waits on a cancel; there is no result to fail.
                    continue
                await store.publish_result(
                    ToolDispatchResult(
                        request_id=request.request_id,
                        success=False,
                        error=str(exc),
                        # Named as a lost device rather than by exception:
                        # part of the frame may have reached it.
                        error_context=RuntimeErrorContext(
                            message=str(exc),
                            code=RUNTIME_ERROR_DEVICE_DISCONNECTED,
                            detail={
                                "device_id": str(self.device_id),
                                "tool_name": request.tool_name,
                                "qualified_tool_id": request.qualified_tool_id,
                            },
                        ),
                        execution_time_ms=0,
                    )
                )


@router.websocket("/{device_id}/connect")
async def device_runtime_connect(
    device_id: UUID,
    websocket: WebSocket,
    db: Session = Depends(get_db),
    session_header: str | None = Header(default=None, alias=RUNTIME_SESSION_HEADER),
    session_query: str | None = Query(default=None, alias="session_id"),
) -> None:
    """
    WebSocket endpoint for device runtime connection.

    The session id is the one issued at registration. Sidecars send it in the
    ``X-Device-Session-Id`` header; the ``session_id`` query is still read for
    sidecars built before the header existed, and the header wins when both
    arrive. A malformed device id is refused by path validation instead of
    raising before the handshake.
    """
    if not settings.enable_client_runtime_bridge:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    session_id = (session_header or session_query or "").strip()
    if not session_id:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    device_uuid = device_id
    service = ClientDeviceService(db)

    # Verify device exists
    device = service.repository.get_by_id(device_uuid)
    if not device:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await websocket.accept()

    try:
        # Start session
        session = await service.start_session(
            device_id=device_uuid,
            session_id=session_id,
        )

        # Invalidate any pending client-tool interrupts that belong to a
        # different session for this device (stale after reconnect).
        try:
            from app.database.session import get_session_factory
            from app.repositories.hitl_interrupt import HITLInterruptRepository

            hitl_repo = HITLInterruptRepository(get_session_factory())
            expired = hitl_repo.expire_stale_client_tool_interrupts(
                device_id=device_uuid,
                current_session_id=session_id,
            )
            if expired:
                # The session id is the socket's bearer credential; never log it.
                logger.info(
                    "Expired %d stale interrupt(s) on device reconnect device=%s",
                    expired,
                    device_uuid,
                )
        except Exception as _exc:
            logger.warning("Interrupt invalidation failed on connect: %s", _exc)

        # Create gateway
        gateway = DeviceRuntimeGateway(
            websocket=websocket,
            device_id=device_uuid,
            session=session,
            service=service,
        )

        # Handle connection
        await gateway.handle_connection()

    except ValueError as e:
        logger.warning(f"Rejected device runtime connection for {device_uuid}: {e}")
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
    except Exception as e:
        logger.error(f"Device runtime connection error: {e}")
        await websocket.close(code=status.WS_1011_INTERNAL_ERROR)


class ConnectedDeviceInfo(BaseModel):
    """Connection status for one of the caller's active device sessions."""

    device_id: str
    session_id: str
    connected_at: str
    last_heartbeat: str
    is_alive: bool


class ConnectedDevicesResponse(BaseModel):
    """The caller's currently connected devices."""

    connected_devices: list[ConnectedDeviceInfo]
    total: int


@router.get("/connected-devices", response_model=ConnectedDevicesResponse)
async def list_connected_devices(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ConnectedDevicesResponse:
    """
    List currently connected devices for the user.

    Returns device IDs and connection status.
    """
    service = ClientDeviceService(db)
    sessions = service.get_active_sessions_for_user(user.id)

    return ConnectedDevicesResponse(
        connected_devices=[
            ConnectedDeviceInfo(
                device_id=str(session.device_id),
                session_id=session.session_id,
                connected_at=session.connected_at.isoformat(),
                last_heartbeat=session.last_heartbeat.isoformat(),
                is_alive=session.is_alive(),
            )
            for session in sessions
        ],
        total=len(sessions),
    )
