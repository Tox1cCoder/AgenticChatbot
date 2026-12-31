"""FR-3: enabled server MCP servers ARE the global-default toolset. Keep it minimal."""

import json
from pathlib import Path

import pytest

from app.ai.mcp_integration import MCPManager

GLOBAL_DEFAULT_SERVERS = {"widgets", "time"}
MACHINE_SPECIFIC_SERVERS = ("desktop-commander", "mcp-server-for-revit", "excel")


def _load_config() -> dict:
    config_path = Path(__file__).resolve().parents[1] / "app" / "ai" / "mcp_config.json"
    return json.loads(config_path.read_text(encoding="utf-8"))


def test_enabled_server_mcp_is_exactly_the_global_default_set():
    servers = _load_config()["servers"]
    enabled = {name for name, spec in servers.items() if spec.get("enabledByDefault")}
    assert enabled == GLOBAL_DEFAULT_SERVERS


def test_machine_specific_servers_are_not_in_the_server_config():
    servers = _load_config()["servers"]
    for name in MACHINE_SPECIFIC_SERVERS:
        assert name not in servers


@pytest.mark.parametrize(
    ("server", "script"),
    [("tavily", "tavily_server.py"), ("brave_image_search", "brave_image_search_server.py")],
)
def test_the_application_s_own_web_providers_are_no_mcp_servers(server, script):
    """The names are free again: a deployment may add a provider's official server."""
    assert server not in _load_config()["servers"]
    assert server not in MCPManager.DEFAULT_SERVERS
    root = Path(__file__).resolve().parents[1]
    assert not (root / "app" / "ai" / "mcp_servers" / script).exists()
