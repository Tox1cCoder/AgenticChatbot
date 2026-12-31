"""FR-3: enabled server MCP servers ARE the global-default toolset. Keep it minimal."""

import json
from pathlib import Path

GLOBAL_DEFAULT_SERVERS = {"widgets", "time", "brave_image_search"}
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


def test_brave_image_search_is_a_reserved_managed_server():
    from app.ai.mcp_integration import MCPManager

    assert "brave_image_search" in MCPManager.DEFAULT_SERVERS


def test_the_servers_own_web_search_is_no_mcp_server():
    """The name is free again: a deployment may add Tavily's official server under it."""
    from app.ai.mcp_integration import MCPManager

    assert "tavily" not in _load_config()["servers"]
    assert "tavily" not in MCPManager.DEFAULT_SERVERS
    root = Path(__file__).resolve().parents[1]
    assert not (root / "app" / "ai" / "mcp_servers" / "tavily_server.py").exists()
