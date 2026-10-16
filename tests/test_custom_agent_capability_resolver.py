from app.services.custom_agent_capability_resolver import (
    client_tool_binding_key,
    client_tool_logical_key,
    resolve_custom_agent_capabilities,
    skill_refs_match,
)

SAVED_TOOL = {
    "type": "client",
    "device_id": "device-a",
    "session_id": "session-a",
    "catalog_version": "1",
    "tool_instance_id": "instance-a",
    "server_name": "desktop-commander",
    "qualified_tool_id": "desktop-commander::read_file",
    "tool_name": "read_file",
}


def _live_tool(**overrides):
    value = {
        "type": "client",
        "device_id": "device-b",
        "session_id": "session-b",
        "catalog_version": "4",
        "tool_instance_id": "instance-b",
        "server_name": "desktop-commander",
        "qualified_tool_id": "desktop-commander::read_file",
        "tool_name": "read_file",
    }
    value.update(overrides)
    return value


def test_same_logical_mcp_rebinds_to_current_device_identity():
    result = resolve_custom_agent_capabilities(
        selected_tool_refs=[SAVED_TOOL],
        selected_skill_refs=[],
        live_tool_refs=[_live_tool()],
        live_skill_refs=[],
        request_device_id="device-b",
        device_available=True,
    )

    assert result.status == "ready"
    assert result.missing_tools == []
    assert result.resolved_client_tool_refs[0]["device_id"] == "device-b"
    assert result.resolved_client_tool_refs[0]["session_id"] == "session-b"
    assert result.resolved_client_tool_refs[0]["tool_instance_id"] == "instance-b"


def test_same_tool_name_under_different_server_is_missing():
    result = resolve_custom_agent_capabilities(
        selected_tool_refs=[SAVED_TOOL],
        selected_skill_refs=[],
        live_tool_refs=[
            _live_tool(
                server_name="other-server",
                qualified_tool_id="other-server::read_file",
            )
        ],
        live_skill_refs=[],
        request_device_id="device-b",
        device_available=True,
    )

    assert result.status == "degraded"
    assert result.resolved_client_tool_refs == []
    assert result.missing_tools[0]["qualified_tool_id"] == ("desktop-commander::read_file")


def test_missing_skill_degrades_and_legacy_server_source_matches_client_once():
    missing = resolve_custom_agent_capabilities(
        selected_tool_refs=[],
        selected_skill_refs=[
            {"source": "client", "lookup_name": "kobo-library", "name": "kobo-library"}
        ],
        live_tool_refs=[],
        live_skill_refs=[],
        request_device_id="device-b",
        device_available=True,
    )
    compatible = resolve_custom_agent_capabilities(
        selected_tool_refs=[],
        selected_skill_refs=[
            {"source": "server", "lookup_name": "kobo-library", "name": "kobo-library"}
        ],
        live_tool_refs=[],
        live_skill_refs=[
            {"source": "client", "lookup_name": "kobo-library", "name": "kobo-library"}
        ],
        request_device_id="device-b",
        device_available=True,
    )

    assert missing.status == "degraded"
    assert missing.missing_skills[0]["lookup_name"] == "kobo-library"
    assert compatible.status == "ready"
    assert missing.warnings == ["Selected skill 'kobo-library' is not available on this device."]


def test_local_dependencies_without_session_are_device_unavailable():
    result = resolve_custom_agent_capabilities(
        selected_tool_refs=[SAVED_TOOL],
        selected_skill_refs=[],
        live_tool_refs=[],
        live_skill_refs=[],
        request_device_id="device-b",
        device_available=False,
    )

    assert result.status == "device_unavailable"
    assert result.resolved_client_tool_refs == []
    assert len(result.warnings) == 1


def test_same_logical_tool_on_non_request_device_is_not_a_candidate():
    result = resolve_custom_agent_capabilities(
        selected_tool_refs=[SAVED_TOOL],
        selected_skill_refs=[],
        live_tool_refs=[_live_tool(device_id="device-b")],
        live_skill_refs=[],
        request_device_id="device-a",
        device_available=True,
    )

    assert result.status == "degraded"
    assert result.resolved_client_tool_refs == []


def test_client_tool_logical_key_rejects_incomplete_or_server_refs():
    assert client_tool_logical_key(SAVED_TOOL) == (
        "desktop-commander",
        "desktop-commander::read_file",
    )
    assert client_tool_logical_key({"type": "client", "qualified_tool_id": "x::y"}) is None
    assert (
        client_tool_logical_key(
            {"type": "server_mcp", "server_name": "x", "qualified_tool_id": "x::y"}
        )
        is None
    )


def test_binding_key_covers_every_submitted_live_identity_field():
    assert client_tool_binding_key(SAVED_TOOL) == (
        "desktop-commander",
        "desktop-commander::read_file",
        "device-a",
        "session-a",
        "1",
        "instance-a",
        "read_file",
    )


def test_duplicate_missing_refs_emit_one_missing_entry_and_warning():
    result = resolve_custom_agent_capabilities(
        selected_tool_refs=[SAVED_TOOL, dict(SAVED_TOOL)],
        selected_skill_refs=[],
        live_tool_refs=[],
        live_skill_refs=[],
        request_device_id="device-b",
        device_available=True,
    )

    assert len(result.missing_tools) == 1
    assert len(result.warnings) == 1


def test_legacy_skill_ref_matches_current_client_ref_but_not_another_name():
    legacy = {"source": "server", "lookup_name": "kobo-library", "name": "kobo-library"}
    current = {"source": "client", "lookup_name": "kobo-library", "name": "kobo-library"}
    other = {"source": "client", "lookup_name": "calendar", "name": "calendar"}

    assert skill_refs_match(legacy, current) is True
    assert skill_refs_match(legacy, other) is False


TAKE100_REF = {"source": "client", "lookup_name": "take100", "name": "take100"}
TAKE100_COMMAND_ID = "skill::take100::run_skill_command"


def _skill_command(**overrides):
    value = {
        "tool_origin": "client_skill",
        "is_client_tool": True,
        "device_id": "device-b",
        "session_id": "session-b",
        "catalog_version": 4,
        "tool_instance_id": "command-b",
        "server_name": "skill_take100",
        "qualified_tool_id": TAKE100_COMMAND_ID,
        "tool_name": "run_skill_command",
    }
    value.update(overrides)
    return value


def _resolve_skills(*, selected_skills, live_tools, live_skills, selected_tools=()):
    return resolve_custom_agent_capabilities(
        selected_tool_refs=list(selected_tools),
        selected_skill_refs=list(selected_skills),
        live_tool_refs=list(live_tools),
        live_skill_refs=list(live_skills),
        request_device_id="device-b",
        device_available=True,
    )


def test_selected_skill_resolves_its_current_command_instance():
    result = _resolve_skills(
        selected_skills=[TAKE100_REF],
        live_tools=[_skill_command()],
        live_skills=[TAKE100_REF],
    )

    assert result.status == "ready"
    [ref] = result.resolved_client_tool_refs
    assert ref["type"] == "client"
    assert ref["qualified_tool_id"] == TAKE100_COMMAND_ID
    assert (ref["session_id"], ref["tool_instance_id"]) == ("session-b", "command-b")


def test_command_ref_follows_session_and_instance_rotation():
    rotated = _skill_command(session_id="session-c", catalog_version=9, tool_instance_id="cmd-c")

    result = _resolve_skills(
        selected_skills=[TAKE100_REF], live_tools=[rotated], live_skills=[TAKE100_REF]
    )

    [ref] = result.resolved_client_tool_refs
    assert (ref["session_id"], ref["catalog_version"], ref["tool_instance_id"]) == (
        "session-c",
        9,
        "cmd-c",
    )


def test_command_id_derives_from_the_live_skill_name():
    selected = {"source": "client", "lookup_name": "legacy-lookup", "name": "take100"}
    live = {"source": "client", "lookup_name": "take100", "name": "take100"}

    result = _resolve_skills(
        selected_skills=[selected], live_tools=[_skill_command()], live_skills=[live]
    )

    assert [ref["qualified_tool_id"] for ref in result.resolved_client_tool_refs] == [
        TAKE100_COMMAND_ID
    ]


def test_a_skill_without_a_command_resolves_no_ref_and_stays_ready():
    result = _resolve_skills(
        selected_skills=[TAKE100_REF], live_tools=[], live_skills=[TAKE100_REF]
    )

    assert result.resolved_client_tool_refs == []
    assert result.status == "ready"
    assert result.missing_tools == []


def test_a_disabled_or_absent_skill_authorizes_no_command():
    result = _resolve_skills(
        selected_skills=[TAKE100_REF], live_tools=[_skill_command()], live_skills=[]
    )

    assert result.resolved_client_tool_refs == []
    assert result.missing_skills == [{"lookup_name": "take100", "name": "take100"}]


def test_a_same_named_mcp_tool_is_not_taken_for_the_skill_command():
    collision = _skill_command(
        tool_origin="client_mcp", qualified_tool_id="mcp::collision", tool_instance_id="mcp-x"
    )
    fake_origin = _skill_command(tool_origin="client_mcp", tool_instance_id="mcp-y")

    result = _resolve_skills(
        selected_skills=[TAKE100_REF],
        live_tools=[collision, fake_origin, _skill_command()],
        live_skills=[TAKE100_REF],
    )

    assert [ref["tool_instance_id"] for ref in result.resolved_client_tool_refs] == ["command-b"]


def test_a_command_on_another_device_is_not_authorized():
    result = _resolve_skills(
        selected_skills=[TAKE100_REF],
        live_tools=[_skill_command(device_id="device-c")],
        live_skills=[TAKE100_REF],
    )

    assert result.resolved_client_tool_refs == []


def test_unselected_skill_commands_are_not_authorized():
    other = _skill_command(
        server_name="skill_other",
        qualified_tool_id="skill::other::run_skill_command",
        tool_instance_id="other-b",
    )
    other_skill = {"source": "client", "lookup_name": "other", "name": "other"}

    result = _resolve_skills(
        selected_skills=[TAKE100_REF],
        live_tools=[other, _skill_command()],
        live_skills=[TAKE100_REF, other_skill],
    )

    assert [ref["tool_instance_id"] for ref in result.resolved_client_tool_refs] == ["command-b"]


def test_repeated_selections_resolve_one_command_ref():
    legacy = {"source": "server", "lookup_name": "take100", "name": "take100"}
    explicit = {**_skill_command(session_id="old", tool_instance_id="old"), "type": "client"}

    result = _resolve_skills(
        selected_skills=[TAKE100_REF, legacy],
        selected_tools=[explicit],
        live_tools=[_skill_command()],
        live_skills=[TAKE100_REF],
    )

    assert [ref["tool_instance_id"] for ref in result.resolved_client_tool_refs] == ["command-b"]
