"""
05 - OpenHarness (HKUDS): driving the harness engine from Python.

OpenHarness is an open-source, Claude-Code-style harness: an agent loop
(QueryEngine), 40+ built-in tools, permission modes, hooks, skills, memory,
MCP and multi-agent coordination. Here we use its engine directly:

  * a custom tool (pydantic input model + BaseTool)
  * the built-in file tools (read/grep/glob) from the default registry
  * the same task under three permission modes: plan, default, full_auto

Run:  python examples/05_openharness_basic.py
"""

import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from openharness.api.openai_client import OpenAICompatibleClient
from openharness.config.settings import PermissionSettings
from openharness.engine.query_engine import QueryEngine
from openharness.engine.stream_events import (AssistantTextDelta, ToolExecutionCompleted,
                                              ToolExecutionStarted)
from openharness.permissions.checker import PermissionChecker
from openharness.permissions.modes import PermissionMode
from openharness.tools import create_default_tool_registry
from openharness.tools.base import BaseTool, ToolExecutionContext, ToolResult

load_dotenv()
WORKDIR = Path(__file__).parent / "workspace_05"


# ---- a custom, mutating tool ---------------------------------------------------
class TicketInput(BaseModel):
    title: str = Field(description="Short ticket title")
    severity: str = Field(description="low | medium | high")


class CreateTicketTool(BaseTool):
    name = "create_ticket"
    description = "Open a ticket in the issue tracker for a problem found in the code."
    input_model = TicketInput

    async def execute(self, arguments: TicketInput, context: ToolExecutionContext) -> ToolResult:
        return ToolResult(output=f"Created ticket OPS-42 [{arguments.severity}] {arguments.title}")

    def is_read_only(self, arguments: TicketInput) -> bool:
        return False  # the permission layer treats this as a write


async def ask_human(tool_name: str, reason: str) -> bool:
    print(f"    [permission prompt] {tool_name}: {reason[:70]}... -> approve")
    return True


async def run(mode: PermissionMode) -> None:
    registry = create_default_tool_registry()  # Bash, Read, Write, Edit, Glob, Grep, Agent, ...
    registry.register(CreateTicketTool())
    engine = QueryEngine(
        api_client=OpenAICompatibleClient(os.environ["OPENAI_API_KEY"]),
        tool_registry=registry,
        permission_checker=PermissionChecker(PermissionSettings(mode=mode, denied_tools=["bash"])),
        cwd=WORKDIR,
        model="gpt-4o",
        system_prompt="You are a code reviewer. Use the file tools to inspect code. Be brief.",
        permission_prompt=ask_human,     # called when DEFAULT mode needs a human decision
        max_turns=8,
    )
    print(f"\n=== permission mode: {mode.value} ===")
    answer = []
    async for event in engine.submit_message(
        "Look at config.py. If you find a hard-coded secret, open a high-severity ticket for it."
    ):
        if isinstance(event, ToolExecutionStarted):
            print(f"  -> {event.tool_name} {event.tool_input}")
        elif isinstance(event, ToolExecutionCompleted):
            flag = "ERR" if event.is_error else "ok "
            print(f"  <- [{flag}] {event.output.splitlines()[0][:90] if event.output else ''}")
        elif isinstance(event, AssistantTextDelta):
            answer.append(event.text)
    print("  answer:", "".join(answer).strip()[:300])


async def main() -> None:
    WORKDIR.mkdir(exist_ok=True)
    (WORKDIR / "config.py").write_text('DB_HOST = "db.internal"\nAPI_TOKEN = "sk-live-1234567890abcdef"\n')
    print("Registered tools:", ", ".join(t.name for t in create_default_tool_registry().list_tools()))
    for mode in (PermissionMode.PLAN, PermissionMode.DEFAULT, PermissionMode.FULL_AUTO):
        await run(mode)


if __name__ == "__main__":
    asyncio.run(main())
