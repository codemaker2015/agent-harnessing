"""
04 - Hermes Agent (Nous Research) as a Python library.

Hermes is a full, self-improving personal-agent harness (70+ tools, skills,
memory, sessions, gateways). Every entry point - CLI, gateway, batch runner -
drives the same `AIAgent` class, so embedding it gives you the whole harness.

Shows: one-shot chat, a custom tool registered into the tool registry,
toolset whitelisting, and multi-turn conversation history.

Run (in the Hermes venv, see README):  python examples/04_hermes_basic.py
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
# Keep Hermes' state (sessions DB, memories, skills) inside this project, not ~/.hermes
os.environ.setdefault("HERMES_HOME", str(Path(__file__).resolve().parent.parent / ".hermes-home"))

from run_agent import AIAgent          # noqa: E402  (import after HERMES_HOME is set)
from tools.registry import registry    # noqa: E402

OPENAI = dict(model="gpt-4o", provider="openai", base_url="https://api.openai.com/v1",
              api_key=os.environ["OPENAI_API_KEY"],
              api_mode="chat_completions")   # avoid the Responses API path


# ---- 1. a custom tool: handler(args: dict, **kw) -> JSON string ----------------
ORDERS = {"ORD-1001": "shipped", "ORD-1002": "held: address verification", "ORD-1003": "delivered"}


def get_order_status(args: dict, **kwargs) -> str:
    oid = args.get("order_id", "").upper()
    return json.dumps({"order_id": oid, "status": ORDERS.get(oid, "not_found")})


registry.register(
    name="get_order_status",
    toolset="orders",                     # toolsets let you whitelist capabilities per agent
    schema={
        "name": "get_order_status",
        "description": "Look up the fulfilment status of a customer order by id (e.g. ORD-1001).",
        "parameters": {"type": "object",
                       "properties": {"order_id": {"type": "string"}},
                       "required": ["order_id"]},
    },
    handler=get_order_status,
)


def main() -> None:
    # ---- 2. the simplest call: chat() returns the final string -----------------
    plain = AIAgent(**OPENAI, quiet_mode=True, skip_memory=True, skip_context_files=True,
                    enabled_toolsets=[], max_iterations=4)
    print("chat():", plain.chat("In one sentence: why do LLM agents need guardrails around tool use?"), "\n")

    # ---- 3. a support agent restricted to the 'orders' toolset -----------------
    tool_log: list[str] = []
    agent = AIAgent(
        **OPENAI,
        quiet_mode=True,                  # no spinners when embedded
        skip_memory=True,                 # stateless service: no MEMORY.md / USER.md
        skip_context_files=True,          # don't load AGENTS.md from cwd
        enabled_toolsets=["orders"],      # whitelist: nothing but our tool (+ tool discovery)
        max_iterations=8,                 # hard budget on tool-calling turns
        ephemeral_system_prompt="You are a concise e-commerce support agent.",
        tool_start_callback=lambda call_id, name, *a, **k: tool_log.append(name),
    )

    r1 = agent.run_conversation("Where are my orders ORD-1001 and ORD-1002?")
    print("Turn 1:", r1["final_response"])
    print("  tools used:", tool_log)

    # ---- 4. multi-turn: pass the previous messages back in --------------------
    r2 = agent.run_conversation("Which of them needs action from me?",
                                conversation_history=r1["messages"])
    print("Turn 2:", r2["final_response"])
    print(f"  transcript length: {len(r2['messages'])} messages")


if __name__ == "__main__":
    main()
