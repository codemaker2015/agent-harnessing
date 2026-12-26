"""
02 - Microsoft Agent Framework: the building blocks of a harness.

Shows: typed function tools, a multi-turn session (client-side history)
and function middleware (a deterministic hook around every tool call).

Run:  python examples/02_maf_basic.py
"""

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Annotated

from dotenv import load_dotenv
from pydantic import Field

from agent_framework import Agent, FunctionInvocationContext, function_middleware, tool
from agent_framework.openai import OpenAIChatClient

load_dotenv()  # MAF does not read .env itself; the client picks up OPENAI_API_KEY

FX = {("USD", "INR"): 88.4, ("EUR", "INR"): 103.1, ("USD", "EUR"): 0.86}


@tool(approval_mode="never_require")
def convert_currency(
    amount: Annotated[float, Field(description="Amount to convert")],
    source: Annotated[str, Field(description="ISO currency code, e.g. USD")],
    target: Annotated[str, Field(description="ISO currency code, e.g. INR")],
) -> str:
    """Convert an amount between currencies using today's internal FX table."""
    rate = FX.get((source.upper(), target.upper()))
    if rate is None:
        return f"No FX rate for {source}->{target}"
    return f"{amount} {source.upper()} = {amount * rate:,.2f} {target.upper()} (rate {rate})"


@tool(approval_mode="never_require")
def get_invoice(invoice_id: Annotated[str, Field(description="Invoice id, e.g. INV-7")]) -> str:
    """Fetch an invoice's amount and currency."""
    invoices = {"INV-7": (1200.0, "USD"), "INV-9": (450.0, "EUR")}
    amount, cur = invoices.get(invoice_id.upper(), (None, None))
    return f"{invoice_id}: {amount} {cur}" if amount else f"{invoice_id} not found"


@function_middleware
async def audit_tool_calls(
    context: FunctionInvocationContext, call_next: Callable[[], Awaitable[None]]
) -> None:
    """A harness hook: runs around every tool call, independent of the model."""
    started = time.perf_counter()
    await call_next()
    ms = (time.perf_counter() - started) * 1000
    result = " ".join(getattr(c, "text", None) or str(c) for c in (context.result or []))
    print(f"   [audit] {context.function.name}({dict(context.arguments)}) -> {result[:60]} ({ms:.1f} ms)")


async def main() -> None:
    agent = Agent(
        client=OpenAIChatClient(model="gpt-4o"),
        name="finance-helper",
        instructions="You are a concise finance assistant. Always use tools for numbers.",
        tools=[get_invoice, convert_currency],
        middleware=[audit_tool_calls],
        default_options={"store": False},  # history kept client-side, in the session
    )

    session = agent.create_session()  # conversation state lives here
    r1 = await agent.run("How much is invoice INV-7 in INR?", session=session)
    print("Turn 1:", r1.text, "\n")

    r2 = await agent.run("And INV-9, also in INR?", session=session)  # relies on the session
    print("Turn 2:", r2.text, "\n")

    r3 = await agent.run("Total of both in INR, one line.", session=session)
    print("Turn 3:", r3.text)
    print(f"\nSession now holds {len(session.to_dict().get('state', {}).get('in_memory', {}).get('messages', []))} messages")


if __name__ == "__main__":
    asyncio.run(main())
