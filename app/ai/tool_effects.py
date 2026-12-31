"""Which tool calls may change something, for a turn that has to survive a crash.

An interactive turn records only the writes a device or skill declares, because
approval depends on that same flag. A background turn may run a call a second
time after its worker died, so there the burden is reversed: a call is recorded
before it is sent unless something the server trusts says it only reads.
"""

from __future__ import annotations

from typing import Any

from app.ai.tool_execution_policy import trusts_mcp_metadata

__all__ = ["READ_ONLY_INTERNAL_TOOLS", "may_write"]

#: This application's own tools that change nothing a repeat could change twice.
#: A new internal tool counts as a write until it is listed here.
READ_ONLY_INTERNAL_TOOLS = frozenset(
    {
        "compose_source_figure",
        "create_answer_visual",
        "dispatch_subagents",
        "hand_off",
        "list_memories",
        "read_past_conversation",
        "read_tool_result",
        "search_documents",
        "search_past_conversations",
        "tool_search",
        "web_open",
        "web_search",
        "write_todos",
    }
)

#: Skill tools that return a skill's text. Its commands are writes.
_READ_ONLY_SKILL_TOOLS = frozenset({"client_skill::activate", "client_skill::read_resource"})


def may_write(identity: Any, tool: Any = None) -> bool:
    """Whether repeating this call could repeat an effect.

    ``identity`` is the resolved provenance of the call. A tool that is not
    bound yet has none to speak for it, and counts as a write.
    """
    if getattr(identity, "mutation", False):
        return True
    metadata = getattr(tool, "metadata", None)
    metadata = metadata if isinstance(metadata, dict) else {}
    origin = getattr(identity, "origin", None)
    if origin == "internal":
        return getattr(tool, "name", None) not in READ_ONLY_INTERNAL_TOOLS
    if origin == "client_skill":
        return getattr(identity, "qualified_tool_id", None) not in _READ_ONLY_SKILL_TOOLS
    # An MCP tool's own word that it only reads counts where it is this application's
    # word, or where the deployment says that it does: in a rule for the tool's exact
    # origin and qualified ID.
    says_it_reads = metadata.get("read_only" if origin == "client_mcp" else "readOnlyHint")
    if says_it_reads is not True:
        return True
    if origin == "server_mcp" and metadata.get("application_bundled") is True:
        return False
    return not trusts_mcp_metadata(origin, getattr(identity, "qualified_tool_id", None))
