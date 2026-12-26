"""
06 - LangGraph / LangChain: an agent as a checkpointed state graph.

Shows: a mutating tool gated by HumanInTheLoopMiddleware (a LangGraph
`interrupt`, resumed with `Command`), a tool-call hook (`wrap_tool_call`
middleware), multi-turn memory via a checkpointer + thread_id, and a step
budget (`recursion_limit`).

Run:  python examples/06_langgraph_basic.py
"""

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware, wrap_tool_call
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

load_dotenv()  # picks up OPENAI_API_KEY

ORDERS = {
    "ORD-1001": {"status": "delivered", "total": 42.50},
    "ORD-1002": {"status": "delivered", "total": 249.00},
    "ORD-1003": {"status": "shipped", "total": 80.00},
}
LEDGER: list[dict] = []  # ground truth: refunds that really executed


# ---- 1. tools: plain typed functions (the docstring is the tool description) ----
def get_order(order_id: str) -> str:
    """Look up an order's status and total."""
    order = ORDERS.get(order_id)
    return f"{order_id}: {order['status']}, total {order['total']:.2f}" if order else "not found"


def refund_order(order_id: str, amount: float) -> str:
    """Refund an amount to the customer for an order. MUTATING."""
    LEDGER.append({"order_id": order_id, "amount": amount})
    return f"Refunded {amount:.2f} for {order_id}"


# ---- 2. hook: middleware that wraps every tool call that actually executes ------
@wrap_tool_call
def audit(request, handler):
    result = handler(request)  # run the tool (or the next middleware)
    call = request.tool_call
    print(f"   [audit] {call['name']}({call['args']}) -> {str(result.content)[:60]}")
    return result


# ---- 3. the approver: stands in for a human -------------------------------------
def approve_or_reject(action: dict) -> dict:
    amount = action["args"]["amount"]
    verdict = "APPROVE" if amount <= 100 else "REJECT"
    print(f"   [approval] {action['name']}(order_id={action['args']['order_id']!r}, amount={amount}) -> {verdict}")
    return {"type": "approve"} if verdict == "APPROVE" else {"type": "reject", "message": "Over the refund limit"}


agent = create_agent(
    ChatOpenAI(model="gpt-4o"),
    tools=[get_order, refund_order],
    system_prompt="You are a concise e-commerce support agent.",
    middleware=[
        HumanInTheLoopMiddleware(interrupt_on={"refund_order": True, "get_order": False}),
        audit,
    ],
    checkpointer=InMemorySaver(),  # state is saved per thread_id -> multi-turn memory
)


def ask(prompt: str, thread_id: str = "support-1") -> str:
    """Run one user turn; whenever the graph pauses on an interrupt, ask the approver and resume."""
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 8}   # step budget (graph supersteps)
    result = agent.invoke({"messages": [("user", prompt)]}, config, version="v2")
    while result.interrupts:  # graph is paused, waiting for a decision
        request = result.interrupts[0].value  # a HITLRequest: every gated call of this model turn
        decisions = [approve_or_reject(a) for a in request["action_requests"]]
        result = agent.invoke(Command(resume={"decisions": decisions}), config, version="v2")
    return result.value["messages"][-1].content


print("Turn 1:", ask("Refund order ORD-1001 in full and order ORD-1002 in full, then tell me what happened."), "\n")
print("Turn 2:", ask("Which of the two refunds actually went through?"), "\n")  # same thread_id
print("Ledger (ground truth):", LEDGER)
