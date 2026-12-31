import os
from datetime import UTC, datetime, tzinfo
from typing import Annotated
from zoneinfo import ZoneInfo

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

mcp = FastMCP("Time")

#: The application's own time zone. The application passes it to its bundled servers.
_CONFIGURED_ZONE = "RUNTIME_TIME_CONTEXT_TIMEZONE"


class ClockReading(BaseModel):
    timezone: str
    iso: str
    epoch_seconds: float
    human_readable: str


def _zone(name: str) -> ZoneInfo | None:
    try:
        return ZoneInfo(name)
    except (KeyError, ValueError, OSError):
        # Unknown, malformed, or a directory of zones such as "America".
        return None


def _requested_zone(name: str) -> tuple[tzinfo, str]:
    if name:
        zone = _zone(name)
        if zone is None:
            raise ValueError(
                "timezone is not an IANA time zone name, such as 'Asia/Tokyo' or 'UTC'"
            )
        return zone, name
    configured = os.environ.get(_CONFIGURED_ZONE, "").strip()
    zone = _zone(configured) if configured else None
    return (zone, configured) if zone else (UTC, "UTC")


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def get_current_time(
    timezone: Annotated[str, Field(max_length=64)] = "",
    format: Annotated[str, Field(max_length=100)] = "%Y-%m-%d %H:%M:%S %Z",
) -> ClockReading:
    """
    Return the current time in an IANA timezone.

    Args:
        timezone: IANA timezone name such as 'UTC', 'America/New_York', 'Europe/London',
            'Asia/Tokyo' or 'Asia/Ho_Chi_Minh'. Leave it out for the application's own
            timezone. An unknown name is an error.

        format: Optional strftime-compatible format string for the human_readable field.
            Format examples:
                '%Y-%m-%d %H:%M:%S' for '2024-01-15 14:30:00'
                '%I:%M %p' for '02:30 PM'
                '%A, %B %d, %Y' for 'Monday, January 15, 2024'
                '%Y-%m-%d %I:%M %p %Z' for '2024-01-15 02:30 PM EST'
    """
    zone, name = _requested_zone(timezone.strip())
    now = datetime.now(zone)
    return ClockReading(
        timezone=name,
        iso=now.isoformat(),
        epoch_seconds=now.timestamp(),
        human_readable=now.strftime(format),
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
