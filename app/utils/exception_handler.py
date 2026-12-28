"""
Centralized exception handler registration for FastAPI API layer.
"""

from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import HTTPException as FastAPIHTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.utils import is_body_allowed_for_status_code
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.exceptions import CustomHTTPException
from app.schemas.responses.api_response import ApiResponse


def _failure(
    status_code: int,
    code: str | None,
    message: str,
    *,
    error: dict[str, Any] | None = None,
    headers: Any = None,
) -> JSONResponse:
    envelope = ApiResponse(success=False, code=code, message=message, error=error)
    return JSONResponse(
        status_code=status_code,
        content=envelope.model_dump(by_alias=True, exclude_none=True),
        headers=headers,
    )


def _status_message(status_code: int) -> str:
    try:
        return HTTPStatus(status_code).phrase
    except ValueError:
        return "The request failed."


def _http_failure(exc: StarletteHTTPException, code: str | None) -> Response:
    """The envelope of an HTTP exception, with the headers that are part of its meaning."""
    if not is_body_allowed_for_status_code(exc.status_code):
        return Response(status_code=exc.status_code, headers=exc.headers)
    if isinstance(exc.detail, str):
        return _failure(exc.status_code, code, exc.detail, headers=exc.headers)
    return _failure(
        exc.status_code,
        code,
        _status_message(exc.status_code),
        error={"detail": jsonable_encoder(exc.detail)},
        headers=exc.headers,
    )


def register_exception_handlers(app: FastAPI):
    @app.exception_handler(CustomHTTPException)
    async def custom_http_exception_handler(request: Request, exc: CustomHTTPException):
        return _http_failure(exc, exc.error_code)

    # Starlette's class is the base of FastAPI's, so this one takes both.
    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException):
        # Only the framework raises the base class itself. Its 404 means that
        # the route does not exist, and clients tell that from a missing record.
        no_route = exc.status_code == 404 and not isinstance(exc, FastAPIHTTPException)
        return _http_failure(exc, "not_found" if no_route else "http_error")

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        error_details: dict[str, list[str]] = {}
        for error in exc.errors():
            error_details.setdefault(".".join(map(str, error["loc"])), []).append(error["msg"])
        return _failure(422, "invalid_input", "Invalid input", error=error_details)

    @app.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception):
        return _failure(500, "internal_server_error", "An internal server error occurred.")
