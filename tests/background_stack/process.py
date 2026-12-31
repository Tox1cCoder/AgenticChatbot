"""What each process of the stack runs: the application's own entry points.

``python -m tests.background_stack.process api <port>`` and so on. Production code
is used as it is, with five additions. The MCP configuration names the test's
server, and web searches go to the test's own web. The moments a write is reserved,
answered and recorded are announced, so a test can end the process exactly there. A
worker logs which job it took, and can be told to renew its lease less often. The
developer's ``.env`` is not read.
"""

from __future__ import annotations

import asyncio
import os
import sys
from functools import partial

WORLD = os.environ["STACK_WORLD_URL"]


def ignore_dotenv() -> None:
    """Read no ``.env``. Call before ``app`` or ``pydantic_settings`` is imported."""
    import dotenv

    dotenv.load_dotenv = lambda *_args, **_options: False
    dotenv.dotenv_values = lambda *_args, **_options: {}


def _use_the_test_mcp_servers() -> None:
    from app.ai.mcp_registry import MCPRegistry

    MCPRegistry._config_path = os.environ["STACK_MCP_CONFIG"]


def _use_the_test_web() -> None:
    from tavily import AsyncTavilyClient

    from app.ai.web_research import providers

    providers.tavily_client = partial(AsyncTavilyClient, api_base_url=f"{WORLD}/web")


async def _announce(point: str, key: str) -> None:
    import httpx

    async with httpx.AsyncClient(timeout=None) as client:
        (await client.post(f"{WORLD}/arrive", json={"point": point, "key": key})).raise_for_status()


def _announce_receipts() -> None:
    from app.repositories.tool_execution_receipt import ToolExecutionReceiptRepository

    reserve = ToolExecutionReceiptRepository.areserve
    record = ToolExecutionReceiptRepository.acomplete

    async def announced_reservation(self, *, scope, key):
        reserved = await reserve(self, scope=scope, key=key)
        if reserved.fresh:
            await _announce("reserved", str(scope.conversation_id))
        return reserved

    async def announced(self, *, key, scope, **values):
        conversation = str(scope.conversation_id)
        await _announce("before-receipt", conversation)
        recorded = await record(self, key=key, scope=scope, **values)
        await _announce("after-receipt", conversation)
        return recorded

    ToolExecutionReceiptRepository.areserve = announced_reservation
    ToolExecutionReceiptRepository.acomplete = announced


def _name_the_job() -> None:
    """Write which job this process took, so a test knows which process to end."""
    from app.services.background_runner import BackgroundRunner

    run = BackgroundRunner._run_claimed

    async def named(self, lease, claimed_at):
        print(f"[stack] running {lease.generation_id}", flush=True)
        return await run(self, lease, claimed_at)

    BackgroundRunner._run_claimed = named


def _set_the_heartbeat() -> None:
    """Renew as seldom as a test wants, so that no heartbeat notices a takeover."""
    renew = os.environ.get("STACK_RENEW_SECONDS")
    if renew:
        from app.services import background_runner

        background_runner.RunnerTiming = partial(
            background_runner.RunnerTiming, renew_seconds=float(renew)
        )


def _api(port: str) -> None:
    import uvicorn

    from app.main import app

    config = uvicorn.Config(app, host="127.0.0.1", port=int(port), log_level="info")
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(uvicorn.Server(config).serve())


def _celery(*arguments: str) -> None:
    from app.workers.celery_app import celery_app

    scan = os.environ.get("STACK_SCAN_SECONDS")
    if scan:
        entry = celery_app.conf.beat_schedule["reconcile-background-generations"]
        entry["schedule"] = float(scan)
    celery_app.start(list(arguments))


def main() -> None:
    role, *arguments = sys.argv[1:]
    ignore_dotenv()
    _use_the_test_mcp_servers()
    _use_the_test_web()
    _announce_receipts()
    if role == "api":
        _api(*arguments)
    else:
        _name_the_job()
        _set_the_heartbeat()
        _celery(role, *arguments)


if __name__ == "__main__":
    main()
