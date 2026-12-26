"""
11 - OpenAI Agents SDK: the support-desk scenario.

Shows: @function_tool with needs_approval (human-in-the-loop interrupts),
RunHooks as the audit hook, SQLiteSession for multi-turn memory and
max_turns as the loop budget.

Run:  python examples/11_openai_agents_sdk_basic.py
"""

import asyncio
import json

from dotenv import load_dotenv

from agents import Agent, RunHooks, Runner, SQLiteSession, function_tool, set_tracing_disabled

load_dotenv()               # the SDK reads OPENAI_API_KEY from the environment
set_tracing_disabled(True)  # traces would otherwise be uploaded to the OpenAI dashboard

ORDERS = {
    "ORD-1001": {"status": "delivered", "total": 42.50},
    "ORD-1002": {"status": "delivered", "total": 249.00},
    "ORD-1003": {"status": "shipped", "total": 80.00},
}
LEDGER: list[dict] = []     # ground truth: refunds that were actually executed


@function_tool
def get_order(order_id: str) -> str:
    """Look up an order's status and total."""
    o = ORDERS.get(order_id)
    return f"{order_id}: {o['status']}, total {o['total']:.2f}" if o else f"{order_id} not found"


@function_tool(needs_approval=True)   # the run pauses before this tool body executes
def refund_order(order_id: str, amount: float) -> str:
    """Refund an amount to the customer for an order."""
    LEDGER.append({"order_id": order_id, "amount": amount})
    return f"Refunded {amount:.2f} for {order_id}"


class AuditHooks(RunHooks):
    """Harness hook: runs around every tool call, independent of the model."""

    async def on_tool_end(self, context, agent, tool, result) -> None:
        print(f"[audit] {tool.name}({context.tool_arguments}) -> {str(result)[:60]}")


def scripted_approver(item) -> bool:
    """Stands in for a human: approve refunds up to 100."""
    args = json.loads(item.arguments)
    ok = args["amount"] <= 100
    print(f"[approval] {item.tool_name}(order_id={args['order_id']}, amount={args['amount']}) "
          f"-> {'APPROVE' if ok else 'REJECT'}")
    return ok


async def run_turn(agent, prompt, session):
    """Run one user turn, resolving approval interruptions until the model is done."""
    result = await Runner.run(agent, prompt, session=session, hooks=AuditHooks(), max_turns=8)
    while result.interruptions:                      # paused: tool calls awaiting a decision
        state = result.to_state()
        for item in result.interruptions:
            if scripted_approver(item):
                state.approve(item)
            else:
                state.reject(item, rejection_message="Refund rejected: amount exceeds the approval limit.")
        result = await Runner.run(agent, state, session=session, hooks=AuditHooks(), max_turns=8)
    return result.final_output


async def main() -> None:
    agent = Agent(
        name="support",
        instructions="You are a concise e-commerce support agent.",
        model="gpt-4o",
        tools=[get_order, refund_order],
    )
    session = SQLiteSession("support-desk")          # in-memory by default; pass db_path to persist

    print("Turn 1:", await run_turn(
        agent, "Refund order ORD-1001 in full and order ORD-1002 in full, then tell me what happened.", session))
    print("\nTurn 2:", await run_turn(agent, "Which of the two refunds actually went through?", session))
    print("\nLedger (ground truth):", LEDGER)


if __name__ == "__main__":
    asyncio.run(main())
