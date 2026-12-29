"""One case: a person, a conversation, a scripted model, and one write of each kind."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.document_index_generation import DocumentIndexGeneration
from tests.background_stack.people import Computer, Person
from tests.background_stack.stack import Process, Stack
from tests.background_stack.world import MODEL, Script

TEXT_TOOL = {"type": "object", "properties": {"text": {"type": "string"}}}


def device_tool(**fields: Any) -> dict[str, Any]:
    """A tool of the person's own computer, as a sidecar lists it."""
    return {
        "name": "save_file",
        "origin": "mcp",
        "server_name": "files",
        "qualified_id": "files::save_file",
        "description": "Save a file",
        "input_schema": TEXT_TOOL,
        **fields,
    }


SKILL_COMMAND = device_tool(
    name="run_skill_command",
    origin="skill",
    server_name="report",
    qualified_id="skill::report::run_skill_command",
    description="Build a report",
)


@dataclass
class Room:
    stack: Stack
    #: How the model starts a conversation of its own kind, such as a plan.
    conversation_options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.world = self.stack.world
        self.case = f"case-{uuid4().hex[:12]}"
        self.person = Person(self.stack.url)
        self.conversation = self.person.conversation(**self.conversation_options)
        self.stack.rooms.append(self)

    def model(
        self,
        steps: Any,
        agent: str = "chat_agent",
        worker: str = "",
        image_status: int | None = None,
    ) -> None:
        marker = f"{self.case}/{worker}" if worker else self.case
        self.world.scripts[marker] = Script(agent=agent, steps=steps, image_status=image_status)

    def submit(self, text: str = "Please do it.", **options: Any) -> dict[str, Any]:
        return self.person.submit(self.conversation, f"{self.case} {text}", **options)

    def computer(self, *tools: dict[str, Any], skills: Any = ()) -> Computer:
        computer = Computer(self.person, self.world, *tools)
        computer.skills = list(skills)
        computer.connect()
        return computer

    def document(self, name: str, content: str) -> str:
        """A document of one chunk, as reading and indexing an upload leaves it."""
        document = uuid4()
        chunk = DocumentChunk(
            document_id=document,
            index_generation_id=document,
            chunk_index=0,
            content=content,
            content_sha256=sha256(content.encode()).hexdigest(),
            char_count=len(content),
            token_count=len(content.split()),
            index_status="indexed",
            qdrant_point_id=str(document),
        )
        generation = DocumentIndexGeneration(
            id=document,
            document_id=document,
            status="active",
            embedding_provider="gemini",
            embedding_model="scripted",
            embedding_dimension=8,
            chunking_version="1",
        )
        with Session(self.stack.engine) as session, session.begin():
            session.add(
                Document(
                    id=document,
                    conversation_id=UUID(self.conversation),
                    filename=name,
                    filename_key=name,
                    file_type="text/plain",
                    status=2,
                )
            )
            session.flush()
            session.add(generation)
            session.flush()
            session.add(chunk)
        return str(document)

    def effects(self, tool: str | None = None) -> list[str]:
        """What the outside world accepted in this case, in order."""
        accepted = self.world.accepted(self.case)
        return [effect.text for effect in accepted if tool in (None, effect.tool)]

    def memories(self) -> list[str]:
        rows = self.stack.rows(
            "SELECT content FROM user_memories WHERE content LIKE :case", case=f"%{self.case}%"
        )
        return [row["content"] for row in rows]

    def answer(self, job: dict[str, Any]) -> dict[str, Any]:
        """The one reply of a conversation of one turn. A second would be a duplicate."""
        history = self.person.history(self.conversation)
        assert [message["sender"] for message in history] == [1, 2], history
        assert history[1]["id"] == job["assistantMessageId"]
        return history[1]

    def record(self) -> list[dict[str, Any]]:
        """What every job of this room came to, for the record of a test run."""
        jobs = self.stack.rows(
            "SELECT g.id, g.assistant_message_id, g.execution_epoch, g.status, g.terminal_reason, "
            "w.recovery_count FROM generations g JOIN generation_work w ON w.generation_id = g.id "
            "WHERE g.conversation_id = :id",
            id=UUID(self.conversation),
        )
        history = self.stack.rows(
            "SELECT id, sender, content FROM messages WHERE conversation_id = :id "
            "ORDER BY created_at",
            id=UUID(self.conversation),
        )
        outcome = {"effects": len(self.effects()) + len(self.memories()), "history": history}
        return [{**job, **outcome} for job in jobs]

    # --- losing the worker ------------------------------------------------------------

    def kill_at(self, gate: Any, job: dict[str, Any]) -> None:
        """Kill the worker when it arrives at ``gate``, and let its lease run out."""
        gate.wait()
        self.stack.lose(self.owner(job))
        gate.open()
        self.stack.expire_lease(job["generationId"])

    def owner(self, job: dict[str, Any]) -> Process:
        return self.stack.owner(job["generationId"])


@dataclass(frozen=True)
class Write:
    """One kind of tool that changes something, ready to be used once in a room."""

    submit: dict[str, Any]
    done: Callable[[], list[str]]
    #: The tool a review names.
    tool: str


def _mail(room: Room) -> Write:
    room.model([[("send_mail", {"text": room.case})], "It is done."])
    return Write({}, room.effects, "send_mail")


def _memory(room: Room) -> Write:
    room.model([[("remember_memory", {"content": room.case})], "It is done."])
    return Write({}, room.memories, "remember_memory")


def _image(room: Room) -> Write:
    room.model(["A red square."], agent="image_generator_agent")
    return Write({}, room.effects, "image_generation")


def _found(name: str, room: Room, tool: dict[str, Any]) -> Write:
    """A tool on the person's computer, which the model has to search for."""
    computer = room.computer(tool)
    search = [("tool_search", {"select": [name]})]
    room.model([search, [(name, {"text": room.case})], "It is done."])
    return Write({"deviceId": computer.id}, room.effects, tool["name"])


def _client_mcp(room: Room) -> Write:
    return _found("client__files__save_file", room, device_tool())


def _skill(room: Room) -> Write:
    return _found("client__report__run_skill_command", room, SKILL_COMMAND)


def _custom_agent(room: Room) -> Write:
    person = room.person
    agent = person.post(
        "/custom-agents",
        name="Mailer",
        prompt="Send mail.",
        description="Sends mail",
        provider_type="gemini",
        model=MODEL,
        tool_refs=[
            {
                "type": "server_mcp",
                "server_name": "office",
                "tool_name": "send_mail",
                "qualified_tool_id": "office::send_mail",
            }
        ],
    )
    path = f"/conversations/{room.conversation}/custom-agents"
    response = person.send("PUT", path, json={"custom_agent_ids": [agent["id"]]})
    assert response.is_success, response.text
    search = [("tool_search", {"select": ["send_mail"]})]
    steps = [search, [("send_mail", {"text": room.case})], "It is done."]
    room.model(steps, agent=agent["runtimeAgentId"])
    return Write({}, room.effects, "send_mail")


def _planning_worker(room: Room) -> Write:
    task = {"task_id": "w1", "objective": f"{room.case}/w1 Send it.", "agent_id": "chat_agent"}
    room.model([[("dispatch_subagents", {"tasks": [task]})], "It is done."], agent="planning_agent")
    room.model([[("send_mail", {"text": room.case})], "Sent."], worker="w1")
    return Write({}, room.effects, "send_mail")


#: Every kind of write a background turn can make.
WRITES: dict[str, Callable[[Room], Write]] = {
    "server_mcp": _mail,
    "memory": _memory,
    "image": _image,
    "client_mcp": _client_mcp,
    "skill": _skill,
    "custom_agent": _custom_agent,
    "planning_worker": _planning_worker,
}


def room_for(stack: Stack, kind: str) -> tuple[Room, Write]:
    options = {"planning_mode_enabled": True} if kind == "planning_worker" else {}
    room = Room(stack, options)
    return room, WRITES[kind](room)
