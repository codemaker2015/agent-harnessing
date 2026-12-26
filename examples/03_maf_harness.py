"""
03 - Microsoft Agent Framework: the batteries-included harness.

`create_harness_agent` wraps a chat client with opinionated defaults:
todo planning, plan/execute modes, file memory, tool-approval middleware,
history persistence and (optionally) compaction. Here we watch the agent
plan with todos and pause for human approval before a risky action.

Run:  python examples/03_maf_harness.py
"""

import asyncio
import warnings
from typing import Annotated

from dotenv import load_dotenv
from pydantic import Field

from agent_framework import Message, TodoProvider, create_harness_agent, tool
from agent_framework.openai import OpenAIChatClient

load_dotenv()
warnings.filterwarnings("ignore", message=r"\[HARNESS\]")  # experimental-API notices

SERVERS = {"web-01": "healthy", "web-02": "disk 97% full", "db-01": "nginx not responding"}


@tool(approval_mode="never_require")
def check_server(name: Annotated[str, Field(description="Server name")]) -> str:
    """Return the health status of a server."""
    return f"{name}: {SERVERS.get(name, 'unknown server')}"


@tool(approval_mode="always_require")  # the harness will pause and ask a human
def restart_service(
    server: Annotated[str, Field(description="Server name")],
    service: Annotated[str, Field(description="Service to restart")],
) -> str:
    """Restart a service on a production server."""
    return f"{service} restarted on {server}"


@tool(approval_mode="always_require")
def clean_disk(server: Annotated[str, Field(description="Server name")]) -> str:
    """Delete rotated logs on a server to free disk space."""
    SERVERS[server] = "healthy (disk 41%)"
    return f"freed 56% disk on {server}"


def human(name: str, args: str) -> bool:
    """Stand-in for a real approval UI. Policy: never restart anything automatically."""
    decision = name != "restart_service"
    print(f"   [human] {name}{args} -> {'APPROVE' if decision else 'REJECT'}")
    return decision


async def main() -> None:
    agent = create_harness_agent(
        OpenAIChatClient(model="gpt-4o"),
        name="sre-agent",
        agent_instructions=("You are an SRE on call. Plan with todos, check every server, fix what is broken, "
                            "mark each todo complete as you go, then report."),
        tools=[check_server, restart_service, clean_disk],
        disable_web_search=True,
        max_context_window_tokens=128_000,   # enables token-budget compaction
        max_output_tokens=4_000,
        default_options={"store": False},    # keep history client-side so compaction can work on it
    )
    print("Context providers :", [type(p).__name__ for p in agent.context_providers])
    print("Agent middleware  :", [type(m).__name__ for m in agent.middleware], "\n")

    session = agent.create_session()  # the harness requires a session (approvals live in it)
    result = await agent.run("Servers web-01, web-02 and db-01 - triage them.", session=session)

    while result.user_input_requests:  # human-in-the-loop
        replies = [r.to_function_approval_response(human(r.function_call.name, r.function_call.arguments))
                   for r in result.user_input_requests]
        result = await agent.run([Message(role="user", contents=replies)], session=session)

    print("\nFINAL REPORT:\n" + result.text)

    todo = next(p for p in agent.context_providers if isinstance(p, TodoProvider))
    items, _ = await todo.store.load_state(session, source_id=todo.source_id)
    print("\nAgent's own todo list:")
    for item in items:
        print(f"  [{'x' if item.is_complete else ' '}] {item.title}")


if __name__ == "__main__":
    asyncio.run(main())
