"""Search refusals, mapped to the API error contract."""

from __future__ import annotations

from fastapi import status

from .http import CustomHTTPException


class SearchConfigurationError(CustomHTTPException):
    """503 — this database cannot compare letters without regard to case."""

    def __init__(self) -> None:
        super().__init__(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Search is not available on this server right now.",
            error_code="search_unavailable",
        )
