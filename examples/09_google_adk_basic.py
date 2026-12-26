"""
09 - Google Agent Development Kit (ADK): a support desk with a gated tool.

Shows: a plain function as a tool, the framework's own human-confirmation gate
(`FunctionTool(require_confirmation=True)`), tool callbacks for auditing,
a per-run LLM-call budget (`RunConfig.max_llm_calls`) and a two-turn session
(`Runner` + `InMemorySessionService`).

ADK is Gemini-first: the model is a plain string ("gemini-2.5-flash"), used natively
with a Gemini API key (no LiteLLM, no Vertex AI).

Run:  python examples/09_google_adk_basic.py
"""

import asyncio
import os

from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.agents.run_config import RunConfig
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import FunctionTool
from google.genai import types

load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.environ.pop("GEMINI_API_KEY")  # the name ADK / google-genai look for
os.environ.pop("GOOGLE_GENAI_USE_VERTEXAI", None)  # use the Gemini API, not Vertex AI
MODEL = "gemini-2.5-flash"

ORDERS = {
    "ORD-1001": {"status": "delivered", "total": 42.50},
    "ORD-1002": {"status": "delivered", "total": 249.00},
    "ORD-1003": {"status": "shipped", "total": 80.00},
}
LEDGER: list[dict] = []  # ground truth: refunds that were actually executed


# ---- 1. tools: plain typed functions; the docstring becomes the description ----
def get_order(order_id: str) -> dict:
    """Look up an order's status and total."""
    return ORDERS.get(order_id) or {"error": "not found"}


def refund_order(order_id: str, amount: float) -> dict:
    """Refund an amount (in dollars) to the customer for an order."""
    LEDGER.append({"order_id": order_id, "amount": amount})
    return {"result": f"Refunded ${amount:.2f} for {order_id}"}


# ---- 2. the approver: a scripted stand-in for a human ----------------------
def approve(order_id: str, amount: float) -> bool:
    ok = amount <= 100
    print(f"[approval] refund_order(order_id={order_id}, amount={amount}) -> {'APPROVE' if ok else 'REJECT'}")
    return ok


# ---- 3. audit hook: after_tool_callback sees args and result ----------------
def audit(tool, args, tool_context, tool_response):
    if tool_context.actions.requested_tool_confirmations:
        return None  # the call is paused for approval, not executed yet
    print(f"[audit] {tool.name}({args}) -> {str(tool_response)[:60]}")
    return None  # None = keep the real result


agent = LlmAgent(
    name="support_desk",
    model=MODEL,
    instruction="You are a concise e-commerce support agent.",
    tools=[
        get_order,
        FunctionTool(refund_order, require_confirmation=True),  # framework-level gate
    ],
    after_tool_callback=audit,
)


# ---- 4. runner loop: answer confirmation requests, then resume --------------
async def ask(runner: Runner, session_id: str, text: str) -> str:
    message = types.Content(role="user", parts=[types.Part(text=text)])
    final = ""
    while message:
        replies = []  # confirmation answers to send back
        async for event in runner.run_async(
            user_id="u1", session_id=session_id, new_message=message,
            run_config=RunConfig(max_llm_calls=8),  # budget per run
        ):
            for call in event.get_function_calls():
                if call.name == "adk_request_confirmation":
                    original = call.args["originalFunctionCall"]
                    ok = approve(**original["args"])
                    replies.append(types.Part(function_response=types.FunctionResponse(
                        id=call.id, name=call.name, response={"confirmed": ok})))
            if event.is_final_response() and event.content and event.content.parts:
                final = event.content.parts[0].text or ""
        message = types.Content(role="user", parts=replies) if replies else None
    return final


async def main() -> None:
    print("Model:", MODEL)
    sessions = InMemorySessionService()
    runner = Runner(app_name="support", agent=agent, session_service=sessions)
    await sessions.create_session(app_name="support", user_id="u1", session_id="s1")

    print("Turn 1:", await ask(runner, "s1", "Refund order ORD-1001 in full and order ORD-1002 in full, then tell me what happened."), "\n")
    print("Turn 2:", await ask(runner, "s1", "Which of the two refunds actually went through?"), "\n")
    print("Ledger (ground truth):", LEDGER)


if __name__ == "__main__":
    asyncio.run(main())
