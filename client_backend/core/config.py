"""
Client backend configuration settings.

All settings can be overridden via environment variables.
"""

import ipaddress
import os
import platform
import secrets
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, DotEnvSettingsSource, PydanticBaseSettingsSource

# Determine platform-appropriate default paths
_IS_WINDOWS = platform.system() == "Windows"
_DEFAULT_PROFILE_ROOT = (
    Path(os.environ.get("LOCALAPPDATA", "~")) / "KaniDesktop"
    if _IS_WINDOWS
    else Path("~/.config/kani-desktop")
)


# Settings that were removed rather than renamed in place. A stale entry in an
# operator's .env.client would otherwise stop the sidecar with pydantic's generic
# "extra inputs are not permitted", which does not say what to do about it.
_REMOVED_SETTINGS = {
    "client_skills_roots": "CLIENT_SKILLS_ROOT",
    "skills_roots": "CLIENT_SKILLS_ROOT",
}


def _read_local_secret(secret_path: Path) -> str:
    if not secret_path.exists():
        return ""
    return secret_path.read_text(encoding="utf-8").strip()


def _load_or_create_local_secret(secret_path: Path) -> str:
    """Load a persisted local secret, creating one on first run.

    Created owner-only (0o600) in one step, so on POSIX there is no moment when
    the default umask leaves the signing secret readable by other users. On
    Windows the mode only sets the read-only bit, which 0o600 leaves clear.
    """
    existing = _read_local_secret(secret_path)
    if existing:
        return existing
    # Left empty by an interrupted first run; O_EXCL below needs it gone.
    secret_path.unlink(missing_ok=True)

    secret = secrets.token_urlsafe(48)
    try:
        descriptor = os.open(secret_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        # Another sidecar process created it first; both must sign with one secret.
        existing = _read_local_secret(secret_path)
        if existing:
            return existing
        raise RuntimeError(
            f"{secret_path} is being created by another process; start the sidecar again"
        ) from None
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(secret)
    return secret


class ClientSettings(BaseSettings):
    """Configuration settings for the client backend."""

    model_config = {
        "env_prefix": "CLIENT_",
        "env_file_encoding": "utf-8",
        "enable_decoding": False,
    }

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        env_file = os.environ.get("CLIENT_ENV_FILE", ".env.client")
        return (
            init_settings,
            env_settings,
            DotEnvSettingsSource(
                settings_cls,
                env_file=env_file,
                env_file_encoding="utf-8",
            ),
            file_secret_settings,
        )

    # Server Connection
    server_api_base_url: str = Field(
        default="http://localhost:8000",
        description="Base URL for the canonical server backend API.",
    )
    server_api_timeout_seconds: int = Field(
        default=60,
        description="Timeout for server API requests in seconds.",
    )
    runtime_connect_timeout_seconds: int = Field(
        default=15,
        gt=0,
        description="Wait for device registration, WebSocket connection and catalog sync.",
    )
    ai_sdk_idle_seconds: float = Field(
        default=60.0,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Silence after which an AI SDK stream from the server counts as lost. The server "
            "sends a comment every 15 seconds while it works, so keep this well above that."
        ),
    )
    stream_max_event_bytes: int = Field(
        default=8 * 1024 * 1024,
        gt=0,
        description=(
            "Largest single SSE line accepted from the server and frame written to the "
            "client, in UTF-8 bytes. Bounds the proxy's buffer per stream."
        ),
    )

    # Local Backend Binding
    backend_host: str = Field(
        default="127.0.0.1",
        description="Host to bind the client backend to. Default loopback only for security.",
    )
    backend_port: int = Field(
        default=8100,
        description="Port for the client backend API.",
    )

    # Profile and Storage
    profile_root: str = Field(
        default=str(_DEFAULT_PROFILE_ROOT.expanduser()),
        description="Root directory for local profile storage.",
    )
    device_name: str = Field(
        default=platform.node() or "UnknownDevice",
        description="Display name for this device.",
    )

    # MCP Configuration
    mcp_config_path: str = Field(
        default="",
        description="Path to the MCP JSON configuration file. Empty means use default in profile.",
    )
    trusted_read_tools: list[str] = Field(
        default=[],
        description=(
            "MCP tools the settings tester may run: comma-separated exact 'server::tool' "
            "IDs. List a tool only after checking that it really only reads; the tester "
            "has no approval step and keeps no record. Empty means none."
        ),
    )
    mcp_startup_timeout_seconds: int = Field(
        default=30,
        description="Timeout for MCP server startup in seconds.",
    )

    # Skills Configuration
    skills_root: str = Field(
        default="",
        description=(
            "Single directory the sidecar scans for skills and installs uploaded "
            "bundles into. Empty means the per-user directory under the profile root."
        ),
    )

    # Workspace Configuration
    workspace_roots: list[str] = Field(
        default=[],
        description="Allowed workspace root directories for filesystem operations.",
    )

    # Local Runtime Execution
    tool_call_timeout_seconds: int = Field(
        default=60,
        description="Default timeout for client-side tool dispatch when the request omits one.",
    )
    sandbox_mode: Literal["off", "workspace"] = Field(
        default="off",
        description=(
            "'workspace' runs Desktop Commander as this profile's sandbox account (see "
            "'python -m client_backend sandbox setup'), confined to workspace_roots. When "
            "workspace_roots is empty it works in a managed workspace under the profile "
            "('<profile_root>/workspace'), a clean folder holding no .git or environment. "
            "If the account is missing or broken, Desktop Commander stays off rather than "
            "running with the user's full rights. 'off' runs it as the signed-in user."
        ),
    )
    max_concurrent_tool_calls: int = Field(
        default=4,
        ge=1,
        description=(
            "Tool requests from the server that run at once. Others wait for a slot "
            "inside their own deadline and are refused, unstarted, when it passes."
        ),
    )

    # Runtime Configuration
    heartbeat_interval_seconds: int = Field(
        default=30,
        description="Interval for sending heartbeats to the server.",
    )
    reconnect_delay_seconds: int = Field(
        default=5,
        description="Delay before attempting to reconnect to the server.",
    )
    max_reconnect_attempts: int = Field(
        default=10,
        description=(
            "Maximum consecutive non-transient runtime failures before giving up. "
            "Network outages and temporary server errors keep retrying until stopped."
        ),
    )

    # Skill Archive Uploads
    skill_upload_max_bytes: int = Field(
        default=25 * 1024 * 1024,
        description="Maximum accepted size of an uploaded skill archive in bytes.",
    )
    skill_upload_max_expanded_bytes: int = Field(
        default=100 * 1024 * 1024,
        description="Maximum total expanded size of one skill archive in bytes.",
    )
    skill_upload_max_file_bytes: int = Field(
        default=50 * 1024 * 1024,
        description="Maximum expanded size of a single archive member in bytes.",
    )
    skill_upload_max_entries: int = Field(
        default=2_000,
        description="Maximum number of entries in one skill archive.",
    )
    skill_upload_max_compression_ratio: int = Field(
        default=200,
        description="Maximum expanded-to-compressed ratio before rejecting an archive.",
    )
    skill_upload_max_path_depth: int = Field(
        default=20,
        description="Maximum number of path components in an archive member name.",
    )
    skill_upload_max_path_chars: int = Field(
        default=240,
        description="Maximum length of a portable archive member path.",
    )
    skill_upload_ttl_seconds: int = Field(
        default=1_800,
        description="Lifetime of a staged, uninstalled skill upload in seconds.",
    )
    skill_operation_receipt_ttl_seconds: int = Field(
        default=3_600,
        description="Lifetime of a terminal installation receipt in seconds.",
    )
    skill_upload_max_outstanding: int = Field(
        default=5,
        description="Maximum concurrently staged uploads per user profile.",
    )
    skill_upload_quota_bytes: int = Field(
        default=250 * 1024 * 1024,
        description="Maximum total staged upload bytes per user profile.",
    )
    skill_upload_rate_limit_count: int = Field(
        default=10,
        description="Maximum upload attempts per user within the rate-limit window.",
    )
    skill_upload_rate_limit_window_seconds: int = Field(
        default=60,
        description="Length of the upload rate-limit window in seconds.",
    )
    skill_install_lock_timeout_seconds: float = Field(
        default=10,
        description="Seconds to wait for a skill mutation lock before failing.",
    )
    skill_catalog_freshness_seconds: float = Field(
        default=1.0,
        description="How long a projected skill catalog may be reused without rescanning.",
    )

    # Document Uploads. The default is the server's MAX_FILE_SIZE_MB (50) in bytes.
    document_upload_max_bytes: int = Field(
        default=50 * 1024 * 1024,
        description=(
            "Maximum declared size of one document upload request, all files together, in "
            "bytes. The sidecar holds the whole request in memory to relay it."
        ),
    )

    # Security. repr=False: tracebacks and test failures print the settings object.
    local_session_secret: str = Field(
        repr=False,
        default="",
        description="Secret key for local session tokens. Auto-generated if empty.",
    )
    local_session_expire_minutes: int = Field(
        default=1440,
        description="Local session expiration in minutes (24 hours default).",
    )
    allowed_origins: list[str] = Field(
        default=[
            # AI SDK frontend
            "http://127.0.0.1:3000",
            "http://localhost:3000",
            "http://[::1]:3000",
            # Streamlit frontend
            "http://127.0.0.1:8501",
            "http://localhost:8501",
        ],
        description="Explicit browser origins allowed to call the sidecar. Never '*'.",
    )
    trust_checks_enabled: bool = Field(
        default=True,
        description=(
            "Require the per-launch client token (X-Kani-Client), a loopback Host and an "
            "allowed Origin on every request. The test suite turns this off; turning it "
            "off on a real install lets any local process or web page drive the sidecar."
        ),
    )
    allow_non_loopback_backend: bool = Field(
        default=False,
        description="Opt in to binding the sidecar off loopback. Exposes local tools.",
    )
    allow_elevated_runtime: bool = Field(
        default=False,
        description=(
            "Opt in to offering local tools while the sidecar runs as administrator. "
            "Every dispatched command then runs with administrator rights."
        ),
    )

    # Logging
    log_level: str = Field(
        default="INFO",
        description="Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).",
    )
    log_to_file: bool = Field(
        default=True,
        description="Enable logging to file in profile directory.",
    )

    # Environment
    environment: str = Field(
        default="development",
        description="Environment (development, staging, production).",
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_settings(cls, data):
        """Fail with the replacement's name instead of "unknown extra field"."""
        if isinstance(data, dict):
            for key, replacement in _REMOVED_SETTINGS.items():
                if key in data:
                    raise ValueError(
                        f"{key.upper()} was removed; set {replacement} to a single "
                        "absolute directory path instead"
                    )
        return data

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, v: str) -> str:
        return v.upper()

    @field_validator("workspace_roots", "trusted_read_tools", mode="before")
    @classmethod
    def _parse_comma_separated(cls, v):
        if isinstance(v, str):
            return [p.strip() for p in v.split(",") if p.strip()]
        return v

    @field_validator("trusted_read_tools")
    @classmethod
    def _require_exact_tool_ids(cls, values: list[str]) -> list[str]:
        for value in values:
            server, separator, tool = value.partition("::")
            if not (server and separator and tool) or "*" in value:
                raise ValueError(f"'{value}' is not an exact tool ID of the form server::tool")
        return values

    @field_validator("skills_root", mode="before")
    @classmethod
    def _normalize_skills_root(cls, v) -> str:
        # One directory, not a list: the sidecar installs uploaded bundles into
        # this path, and "install into one of several roots" has no answer. A
        # comma is therefore an error rather than a path with a comma in it.
        raw = str(v or "").strip()
        if not raw:
            return ""
        if "," in raw:
            raise ValueError(
                "skills_root takes a single directory; CLIENT_SKILLS_ROOT is not a list"
            )
        expanded = Path(raw).expanduser()
        if not expanded.is_absolute():
            # The sidecar's working directory depends on how it was launched, so
            # a relative root would resolve differently per launcher.
            raise ValueError(f"skills_root '{raw}' must be an absolute path")
        return str(expanded)

    @field_validator("profile_root", mode="before")
    @classmethod
    def _normalize_profile_root(cls, v: str) -> str:
        if v is None or not str(v).strip():
            return str(_DEFAULT_PROFILE_ROOT.expanduser())
        return str(Path(v).expanduser())

    @field_validator("device_name", mode="before")
    @classmethod
    def _normalize_device_name(cls, v: str) -> str:
        if v is None or not str(v).strip():
            return platform.node() or "UnknownDevice"
        return str(v).strip()

    @field_validator("mcp_config_path", mode="before")
    @classmethod
    def _normalize_optional_path(cls, v: str) -> str:
        if not v:
            return ""
        return str(Path(v).expanduser())

    @field_validator("workspace_roots", mode="after")
    @classmethod
    def _normalize_path_list(cls, values: list[str]) -> list[str]:
        return [str(Path(value).expanduser()) for value in values]

    @field_validator(
        "skill_upload_max_bytes",
        "skill_upload_max_expanded_bytes",
        "skill_upload_max_file_bytes",
        "skill_upload_max_entries",
        "skill_upload_max_compression_ratio",
        "skill_upload_max_path_depth",
        "skill_upload_max_path_chars",
        "skill_upload_ttl_seconds",
        "skill_operation_receipt_ttl_seconds",
        "skill_upload_max_outstanding",
        "skill_upload_quota_bytes",
        "skill_upload_rate_limit_count",
        "skill_upload_rate_limit_window_seconds",
        "skill_install_lock_timeout_seconds",
        "skill_catalog_freshness_seconds",
        "document_upload_max_bytes",
        mode="after",
    )
    @classmethod
    def _require_positive_limit(cls, value: int | float, info) -> int | float:
        # A zero or negative bound would silently disable the limit it names,
        # which is the difference between "small archives only" and "any
        # archive". Fail at construction instead.
        if value <= 0:
            raise ValueError(f"{info.field_name} must be greater than zero")
        return value

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def _parse_allowed_origins(cls, value) -> list[str]:
        if isinstance(value, str):
            candidates = [origin.strip() for origin in value.split(",")]
        else:
            candidates = [str(origin).strip() for origin in value or []]

        origins = [origin for origin in candidates if origin]
        if not origins:
            raise ValueError("allowed_origins must list at least one explicit origin")

        for origin in origins:
            if origin == "*":
                raise ValueError(
                    "allowed_origins must not contain '*'; the sidecar exposes local "
                    "tool execution and requires explicit browser origins"
                )
            parsed = urlsplit(origin)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.netloc
                or parsed.path
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError(
                    f"allowed_origins entry '{origin}' is not a scheme://host[:port] origin"
                )
        return origins


@lru_cache
def get_client_settings() -> ClientSettings:
    """Get client settings with caching."""
    return ClientSettings()


def _is_loopback_host(host: str) -> bool:
    """Report whether a bind host reaches only this machine."""
    normalized = (host or "").strip().strip("[]").lower()
    if normalized in {"localhost", ""}:
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        # A hostname we cannot resolve to a loopback literal is treated as
        # remote-reachable; the operator opts in explicitly if it is not.
        return False


def initialize_client_environment(settings: ClientSettings | None = None) -> ClientSettings:
    """Apply runtime-only filesystem setup for the client environment."""

    resolved_settings = settings or get_client_settings()
    if not _is_loopback_host(resolved_settings.backend_host) and not (
        resolved_settings.allow_non_loopback_backend
    ):
        raise ValueError(
            f"backend_host '{resolved_settings.backend_host}' is not loopback. The sidecar "
            "executes local tools and skill commands, so binding it to a reachable "
            "interface requires setting allow_non_loopback_backend=true explicitly."
        )

    profile_path = Path(resolved_settings.profile_root)
    profile_path.mkdir(parents=True, exist_ok=True)

    if not resolved_settings.local_session_secret:
        resolved_settings.local_session_secret = _load_or_create_local_secret(
            profile_path / ".local_session_secret"
        )

    return resolved_settings


class _ClientSettingsProxy:
    """Lazy proxy so importing config does not freeze a settings snapshot immediately."""

    def __getattr__(self, name: str):
        return getattr(get_client_settings(), name)

    def __setattr__(self, name: str, value):
        setattr(get_client_settings(), name, value)

    def __repr__(self) -> str:
        return repr(get_client_settings())


# Global lazy settings proxy
client_settings = _ClientSettingsProxy()
