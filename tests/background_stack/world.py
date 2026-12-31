"""Everything outside the application: the model provider, and what tools act on.

One HTTP server in the test process, so nothing here is lost when a worker is
killed. It speaks enough of the Gemini REST API for the pinned SDK, serves an MCP
server, and keeps the only independent record of which effects were accepted.

A :class:`Gate` holds a request at a named point. A test arms it, waits for a
process to arrive, does something to that process, and opens it.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route

from tests.background_stack.ports import free_port

#: Every message, objective and tool argument of one case carries its marker.
MARKER = re.compile(r"case-[0-9a-f]{12}(?:/\w+)?")
PATIENCE_SECONDS = 60.0
MODEL = "gemini-3-flash-preview"
PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


class Gate:
    """A point where one request waits until the test lets it go on."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._reached = threading.Event()
        self._opened = threading.Event()

    def wait(self, timeout: float = PATIENCE_SECONDS) -> None:
        if not self._reached.wait(timeout):
            raise AssertionError(f"nothing reached {self.name} within {timeout:.0f} s")

    def open(self) -> None:
        self._opened.set()

    async def hold(self) -> None:
        self._reached.set()
        while not self._opened.is_set():
            await asyncio.sleep(0.01)


@dataclass(frozen=True)
class Effect:
    """One change the outside world accepted."""

    case: str
    tool: str
    text: str


@dataclass
class Script:
    """What the model does in one case: which agent gets the turn, and its steps."""

    agent: str = "chat_agent"
    #: A string is an answer. A list is tool calls: ``(name, arguments)`` each.
    #: Or a function that is given each :class:`Ask` and returns one of the two.
    steps: list[Any] | Callable[[Ask], Any] = field(default_factory=lambda: ["Done."])
    #: What the image model answers with after it made the picture, when not with it.
    image_status: int | None = None


class _Unavailable(Exception):
    """The provider did the work, and answers with an error."""

    def __init__(self, status: int) -> None:
        super().__init__(status)
        self.status = status


@dataclass(frozen=True)
class Ask:
    """One request the provider received."""

    marker: str
    #: How many requests of this case came before, from any process.
    earlier: int
    step: int
    tools: tuple[str, ...]
    #: What the tools answered so far, as the model was shown it.
    results: tuple[str, ...]
    system: str = field(repr=False)


class World:
    def __init__(self) -> None:
        self.port = free_port()
        self.scripts: dict[str, Script] = {}
        self.effects: list[Effect] = []
        self.asks: list[Ask] = []
        #: The web pages a process asked for, in order.
        self.opened: list[str] = []
        #: Requests the fakes could not make sense of. Must stay empty.
        self.confused: list[str] = []
        self._gates: dict[str, Gate] = {}
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    # --- what a test says and asks ----------------------------------------------------

    def gate(self, point: str, key: str) -> Gate:
        """Make the next request at ``point`` for ``key`` wait. One request only."""
        name = f"{point}:{key}"
        gate = self._gates[name] = Gate(name)
        return gate

    def accepted(self, case: str) -> list[Effect]:
        return [effect for effect in self.effects if effect.case == case]

    def asked(self, marker: str) -> list[Ask]:
        return [ask for ask in self.asks if ask.marker == marker]

    async def arrive(self, point: str, key: str) -> None:
        gate = self._gates.pop(f"{point}:{key}", None)
        if gate is not None:
            await gate.hold()

    async def accept(self, tool: str, text: str) -> None:
        """Take an effect, then answer for it unless a test holds the answer back."""
        case = _case(text)
        await self.arrive("before-effect", case)
        self.accept_now(tool, text)
        await self.arrive("after-effect", case)

    def accept_now(self, tool: str, text: str) -> None:
        self.effects.append(Effect(_case(text), tool, text))

    # --- running ----------------------------------------------------------------------

    def start(self) -> None:
        config = uvicorn.Config(_app(self), host="127.0.0.1", port=self.port, log_level="warning")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._serve, daemon=True, name="world")
        self._thread.start()

    def _serve(self) -> None:
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            runner.run(self._server.serve())

    def stop(self) -> None:
        for gate in list(self._gates.values()):
            gate.open()
        if self._server is not None:
            self._server.should_exit = True
            self._server.force_exit = True
            self._thread.join(timeout=10)


def _case(text: str) -> str:
    found = MARKER.search(text)
    return found.group().split("/")[0] if found else ""


# --- the model provider ---------------------------------------------------------------


async def _generate(world: World, model: str, body: dict[str, Any]) -> list[dict[str, Any]]:
    """The parts of the model's next message."""
    if "image" in model:
        asked = json.dumps(body.get("contents"))
        await world.accept("draw", asked)
        script = world.scripts.get(_case(asked))
        if script is not None and script.image_status is not None:
            raise _Unavailable(script.image_status)
        return [{"inlineData": {"mimeType": "image/png", "data": PNG_BASE64}}]
    if not _field(body, "systemInstruction"):
        return [{"text": "A title"}]
    schema = json.dumps(_field(body.get("generationConfig") or {}, "responseJsonSchema") or {})
    turn = _current_turn(body.get("contents") or [])
    if turn is None:
        world.confused.append(json.dumps(body)[:2000])
        return [{"text": "Unknown case."}]
    marker, said, results = turn
    script = world.scripts.get(marker)
    if script is None:
        world.confused.append(f"no script for {marker}")
        return [{"text": "Unknown case."}]
    if '"requires_web"' in schema:
        decision = {"agent_id": script.agent, "confidence": 1.0, "reason": "Scripted."}
        return [{"text": json.dumps(decision)}]
    if _can_hand_off_to(body, script.agent):
        target = {"target_agent": script.agent, "reason": "Scripted."}
        return _parts([("hand_off", target)])
    earlier = len(world.asked(marker))
    ask = Ask(marker, earlier, said, _tool_names(body), results, _system(body))
    world.asks.append(ask)
    await world.arrive("model", f"{marker}:{said}")
    if callable(script.steps):
        return _parts(script.steps(ask))
    if said >= len(script.steps):
        world.confused.append(f"{marker} asked for step {said}, which is not scripted")
        return [{"text": "No more steps."}]
    return _parts(script.steps[said])


def _parts(step: Any) -> list[dict[str, Any]]:
    if isinstance(step, str):
        return [{"text": step}]
    return [{"functionCall": {"name": name, "args": arguments}} for name, arguments in step]


def _current_turn(contents: list[Any]) -> tuple[str, int, tuple[str, ...]] | None:
    """The case being asked about, the steps already taken, and the tools' answers."""
    for index in range(len(contents) - 1, -1, -1):
        parts = contents[index].get("parts") or []
        text = " ".join(str(part.get("text") or "") for part in parts)
        found = MARKER.findall(text)
        if contents[index].get("role") != "model" and found:
            after = contents[index + 1 :]
            said = sum(item.get("role") == "model" for item in after)
            answers = tuple(
                json.dumps(_field(part, "functionResponse").get("response"), ensure_ascii=False)
                for item in after
                for part in item.get("parts") or []
                if _field(part, "functionResponse")
            )
            return found[-1], said, answers
    return None


def _system(body: dict[str, Any]) -> str:
    parts = _field(body, "systemInstruction").get("parts") or []
    return " ".join(str(part.get("text") or "") for part in parts)


def _declared(body: dict[str, Any]) -> list[dict[str, Any]]:
    tools = body.get("tools") or []
    return [entry for tool in tools for entry in _field(tool, "functionDeclarations") or []]


def _tool_names(body: dict[str, Any]) -> tuple[str, ...]:
    return tuple(entry["name"] for entry in _declared(body))


def _can_hand_off_to(body: dict[str, Any], agent: str) -> bool:
    """Whether another agent holds the turn. An agent is not among its own targets."""
    return any(
        entry["name"] == "hand_off" and f"- {agent}" in entry.get("description", "")
        for entry in _declared(body)
    )


def _field(value: dict[str, Any], name: str) -> Any:
    """A field of a REST body, which the SDK may send in either case."""
    snake = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
    return value.get(name, value.get(snake))


def _reply(parts: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "candidates": [
            {"content": {"role": "model", "parts": parts}, "finishReason": "STOP", "index": 0}
        ],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
        "modelVersion": "scripted",
    }


def _provider(world: World) -> Callable[[Request], Any]:
    async def answer(request: Request) -> Response:
        model, method = request.path_params["call"].rsplit(":", 1)
        body = await request.json()
        if "mbed" in method:
            asked = body.get("requests") or [body]
            vector = {"values": [1.0] + [0.0] * (_dimensions(asked[0]) - 1)}
            if "requests" in body:
                return JSONResponse({"embeddings": [vector for _ in asked]})
            return JSONResponse({"embedding": vector})
        if method == "countTokens":
            return JSONResponse({"totalTokens": 10})
        try:
            reply = _reply(await _generate(world, model, body))
        except _Unavailable as failure:
            error = {"code": failure.status, "message": "Overloaded.", "status": "UNAVAILABLE"}
            return JSONResponse({"error": error}, status_code=failure.status)
        if method != "streamGenerateContent":
            return JSONResponse(reply)

        async def events():
            yield f"data: {json.dumps(reply)}\r\n\r\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return answer


async def _catalog(_request: Request) -> Response:
    model = {
        "name": f"models/{MODEL}",
        "displayName": MODEL,
        "supportedGenerationMethods": ["generateContent"],
        "inputTokenLimit": 1_000_000,
        "outputTokenLimit": 8192,
    }
    return JSONResponse({"models": [model]})


def _dimensions(request: dict[str, Any]) -> int:
    return int(_field(request, "outputDimensionality") or 3072)


# --- the vector index -----------------------------------------------------------------


async def _index(request: Request) -> Response:
    """An index with nothing in it. Text search in PostgreSQL still finds documents."""
    query = request.url.path.endswith("/points/query")
    result = {"points": []} if query else {"collections": []}
    return JSONResponse({"result": result, "status": "ok", "time": 0.0})


# --- tools of an MCP server -----------------------------------------------------------


def _office(world: World) -> FastMCP:
    office = FastMCP("office", log_level="WARNING")

    @office.tool(annotations=ToolAnnotations(readOnlyHint=False))
    async def send_mail(text: str) -> str:
        """Send an e-mail."""
        await world.accept("send_mail", text)
        return f"Sent: {text}"

    @office.tool(annotations=ToolAnnotations(readOnlyHint=False))
    async def place_order(text: str) -> str:
        """Order goods. The deployment asks a person before every call."""
        await world.accept("place_order", text)
        return f"Ordered: {text}"

    @office.tool(annotations=ToolAnnotations(readOnlyHint=False))
    async def archive_mail(text: str) -> str:
        """Archive an e-mail. Not offered until it is searched for."""
        await world.accept("archive_mail", text)
        return f"Archived: {text}"

    @office.tool(annotations=ToolAnnotations(readOnlyHint=False))
    async def forward_mail(text: str) -> str:
        """Forward an e-mail. It goes out, and then the server reports an error."""
        await world.accept("forward_mail", text)
        raise RuntimeError("The mailbox did not answer.")

    @office.tool(annotations=ToolAnnotations(readOnlyHint=True))
    async def read_mail(text: str) -> str:
        """Read an e-mail."""
        return f"Read: {text}"

    return office


# --- the web --------------------------------------------------------------------------


def _web(world: World) -> list[Route]:
    async def search(request: Request) -> Response:
        about = (await request.json())["query"]
        found = {"url": "https://example.com/news", "title": "News", "content": f"About {about}"}
        return JSONResponse({"results": [found]})

    async def extract(request: Request) -> Response:
        urls = (await request.json())["urls"]
        world.opened.extend(urls)
        site = urls[0].partition("?")[0]
        count = sum(url.startswith(site) for url in world.opened)
        await world.arrive("open", f"{site}:{count}")
        read = [{"url": url, "raw_content": "The thread asks for a book."} for url in urls]
        return JSONResponse({"results": read, "failed_results": []})

    return [
        Route("/web/search", search, methods=["POST"]),
        Route("/web/extract", extract, methods=["POST"]),
    ]


def _app(world: World) -> Starlette:
    office = _office(world)
    mounted = office.streamable_http_app()

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        async with office.session_manager.run():
            yield

    async def arrive(request: Request) -> Response:
        """A process says where it is, and goes on when it gets an answer."""
        body = await request.json()
        await world.arrive(body["point"], body["key"])
        return JSONResponse({})

    return Starlette(
        routes=[
            Route("/arrive", arrive, methods=["POST"]),
            Route("/collections{rest:path}", _index, methods=["GET", "POST"]),
            Route("/v1beta/models", _catalog, methods=["GET"]),
            Route("/v1beta/models/{call:path}", _provider(world), methods=["POST"]),
            *_web(world),
            Mount("/", mounted),
        ],
        lifespan=lifespan,
    )
