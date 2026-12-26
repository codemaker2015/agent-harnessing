"""
13 - PydanticAI: a typed agent loop with approval gates as a first-class concept.

Shows: typed function tools, human-in-the-loop approval (`requires_approval=True`
+ `DeferredToolRequests` / `DeferredToolResults`), a `Hooks` capability for audit
logging, `UsageLimits` as a budget, and multi-turn via `message_history`
(PydanticAI agents are stateless: you carry the history yourself).

Run:  python examples/13_pydanticai_basic.py
"""

import asyncio

from dotenv import load_dotenv
from pydantic_ai import (
    Agent,
    DeferredToolRequests,
    DeferredToolResults,
    RunContext,
    ToolApproved,
    ToolDenied,
    UsageLimits,
)
from pydantic_ai.capabilities import Hooks

load_dotenv()  # PydanticAI reads OPENAI_API_KEY from the environment

ORDERS = {
    "ORD-1001": {"status": "delivered", "total": 42.50},
    "ORD-1002": {"status": "delivered", "total": 249.00},
    "ORD-1003": {"status": "shipped", "total": 80.00},
}
LEDGER: list[dict] = []  # ground truth: refunds that were actually executed

# ---- 1. audit hook: a capability that runs around every tool call, outside the model ----
hooks = Hooks()


@hooks.on.after_tool_execute
async def audit(ctx: RunContext, *, call, tool_def, args, result):
    print(f"   [audit] {call.tool_name}({args}) -> {str(result)[:60]}")
    return result


# ---- 2. agent: model, system prompt, hooks; output may be text OR a deferred request ----
agent = Agent(
    "openai:gpt-4o",
    instructions="You are a concise e-commerce support agent.",
    output_type=[str, DeferredToolRequests],
    capabilities=[hooks],
)


@agent.tool_plain
def get_order(order_id: str) -> str:
    """Look up an order's status and total."""
    o = ORDERS.get(order_id.upper())
    return f"{order_id}: {o['status']}, total {o['total']:.2f}" if o else f"{order_id} not found"


@agent.tool_plain(requires_approval=True)  # the run pauses here until someone approves
def refund_order(order_id: str, amount: float) -> str:
    """Refund an amount to the customer for an order."""
    LEDGER.append({"order_id": order_id.upper(), "amount": amount})
    return f"Refunded {amount:.2f} for {order_id}"


# ---- 3. scripted approver: stands in for a human ----
def decide(requests: DeferredToolRequests) -> DeferredToolResults:
    results = DeferredToolResults()
    for call in requests.approvals:
        args = call.args_as_dict()
        ok = args["amount"] <= 100
        print(f"   [approval] {call.tool_name}(order_id={args['order_id']}, amount={args['amount']}) "
              f"-> {'APPROVE' if ok else 'REJECT'}")
        results.approvals[call.tool_call_id] = (
            ToolApproved() if ok else ToolDenied("Refund rejected by approver: amount over limit.")
        )
    return results


async def ask(prompt: str, history: list | None = None):
    """Run the agent; while it answers with DeferredToolRequests, collect approvals and resume."""
    limits = UsageLimits(request_limit=8)  # budget per run: at most 8 model requests
    result = await agent.run(prompt, message_history=history, usage_limits=limits)
    while isinstance(result.output, DeferredToolRequests):
        result = await agent.run(
            None,
            message_history=result.all_messages(),
            deferred_tool_results=decide(result.output),
            usage_limits=limits,
        )
    return result


async def main() -> None:
    r1 = await ask("Refund order ORD-1001 in full and order ORD-1002 in full, then tell me what happened.")
    print("Turn 1:", r1.output, "\n")

    # Stateless by design: the same conversation = hand the previous messages back in.
    r2 = await ask("Which of the two refunds actually went through?", history=r1.all_messages())
    print("Turn 2:", r2.output, "\n")

    print(f"Messages in history: {len(r2.all_messages())}")
    print("Ledger (ground truth):", LEDGER)


if __name__ == "__main__":
    asyncio.run(main())
