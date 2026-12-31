import json
from pathlib import Path

from app.ai.deferred_tool_binding import RAW_WEB_TOOL_NAMES, ordinary_excluded_tool_names
from app.ai.mcp_integration import MCPManager

APP = Path(__file__).parents[1] / "app"

FORBIDDEN = (
    "selected_image_sink",
    "offer_selected_images",
    "select_brave_candidates",
    "anchor_image_items_by_query",
    "create_image_search_tool",
    "build_image_candidates_from_tool_result",
    "extract_images_from_tool_result",
)


def test_superseded_web_image_symbols_are_absent_from_production() -> None:
    root = Path(__file__).parents[1] / "app"
    production = "\n".join(
        path.read_text(encoding="utf-8")
        for path in root.rglob("*.py")
        if "alembic" not in path.parts
    )

    assert not {symbol for symbol in FORBIDDEN if symbol in production}


def test_raw_provider_tools_are_excluded_from_ordinary_binding() -> None:
    assert ordinary_excluded_tool_names() >= RAW_WEB_TOOL_NAMES


def test_pending_web_image_expiry_is_wired_to_periodic_cleanup() -> None:
    cleanup = (Path(__file__).parents[1] / "app" / "workers" / "cleanup_tasks.py").read_text(
        encoding="utf-8"
    )

    assert "web_image_repo.arelease_expired(now)" in cleanup


async def test_the_bundled_servers_offer_exactly_these_tools() -> None:
    """What discovery can find on a fresh deployment, and what each tool declares."""
    config = json.loads((APP / "ai" / "mcp_config.json").read_text(encoding="utf-8"))
    assert set(config["servers"]) == {"widgets", "time"}

    manager = MCPManager()
    try:
        offered = {tool.name: tool for tool in await manager.get_tools()}
    finally:
        await manager.cleanup()

    assert {name: tool.metadata["qualified_tool_id"] for name, tool in offered.items()} == {
        "get_current_time": "time::get_current_time",
        "session_list_widgets": "widgets::session_list_widgets",
        "widget_close": "widgets::widget_close",
        "widget_create": "widgets::widget_create",
        "widget_get_state": "widgets::widget_get_state",
        "widget_update": "widgets::widget_update",
    }
    assert {name: set(tool.args_schema.get("required", [])) for name, tool in offered.items()} == {
        "get_current_time": set(),
        "session_list_widgets": {"session_id"},
        "widget_close": {"widget_id"},
        "widget_create": {"session_id", "initial_state"},
        "widget_get_state": {"widget_id"},
        "widget_update": {"widget_id", "state", "version"},
    }
    assert not RAW_WEB_TOOL_NAMES & set(offered)


def test_no_production_module_starts_a_web_provider_as_an_mcp_server() -> None:
    scripts = {path.name for path in (APP / "ai" / "mcp_servers").glob("*.py")}

    assert scripts == {"calculator_server.py", "time_server.py", "widgets_server.py"}
