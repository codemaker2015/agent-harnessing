"""
10 - Google ADK: turning the framework into a harness (same SRE scenario as 03).

ADK has no "harness agent" preset like MAF's; you assemble its parts: App compaction,
FunctionTool(require_confirmation), before_tool_callback, RunConfig, session state.
Todo tools, the completion check and the audit log are DIY (a finding).
Model: native Gemini. ADK's planners (BuiltInPlanner = thinking budget, PlanReActPlanner = prose plan)
work with it but keep no inspectable plan, so the completion check uses the todo tools instead.

Run:  python examples/10_google_adk_harness.py
"""

import asyncio
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.agents.run_config import RunConfig
from google.adk.apps import App
from google.adk.apps.app import EventsCompactionConfig
from google.adk.models import Gemini
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import FunctionTool, ToolContext
from google.genai import types

load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.environ.pop("GEMINI_API_KEY")  # the name ADK / google-genai look for
os.environ.pop("GOOGLE_GENAI_USE_VERTEXAI", None)  # use the Gemini API, not Vertex AI

SERVERS = {"web-01": "healthy", "web-02": "disk 97% full", "db-01": "nginx not responding"}
AUDIT = Path(__file__).parent / "workspace_10" / "audit.jsonl"
AUDIT.parent.mkdir(exist_ok=True)
AUDIT.write_text("")  # fresh log per run; the code only ever appends
MODEL_ID = "gemini-2.5-flash"  # native Gemini; the free tier is rate-limited, so retry 429/503
MODEL = Gemini(model=MODEL_ID, retry_options=types.HttpRetryOptions(
    attempts=6, initial_delay=5, max_delay=40, http_status_codes=[429, 503]))


# ---- tools ----
def check_server(name: str) -> str:
    """Return the health status of a server."""
    return f"{name}: {SERVERS.get(name, 'unknown server')}"


def clean_disk(server: str) -> str:
    """Delete rotated logs on a server to free disk space."""
    SERVERS[server] = "healthy (disk 41%)"
    return f"freed 56% disk on {server}"


def restart_service(server: str, service: str) -> str:
    """Restart a service on a production server."""
    return f"{service} restarted on {server}"  # never reached: policy_gate blocks it


# ---- 1. planning: DIY todo tools; the plan lives in ADK session state --------
# one state key per todo, so parallel tool calls never overwrite each other
def write_todos(todos: list[str], tool_context: ToolContext) -> str:
    """Create the todo list (replaces any previous one)."""
    for i in range(1, len(tool_context.state.get("todos", [])) + 1):
        tool_context.state[f"done:{i}"] = False  # a new plan starts with nothing done
    tool_context.state["todos"] = todos
    return f"{len(todos)} todos created"


def complete_todo(number: int, tool_context: ToolContext) -> str:
    """Mark todo number N (1-based) as complete."""
    n = len(tool_context.state.get("todos", []))
    if not 1 <= number <= n:
        return f"error: there is no todo {number}; valid numbers are 1..{n}"
    tool_context.state[f"done:{number}"] = True
    return f"todo {number} complete"


def open_todos(state) -> list[str]:
    todos = state.get("todos") or ["(no todo list yet - call write_todos first)"]
    return [f"{i}. {t}" for i, t in enumerate(todos, 1) if not state.get(f"done:{i}")]


# ---- 5. audit log: one JSONL line per attempt, written where the decision is made
def audit(tool: str, args: dict, decision: str, result) -> None:
    rec = {"ts": round(time.time(), 2), "tool": tool, "args": args, "decision": decision, "result": str(result)[:200]}
    with AUDIT.open("a", encoding="utf-8") as f:  # append-only
        f.write(json.dumps(rec) + "\n")


# ---- 2. approval tiers: policy deny (code, no human) ---------------------------
def policy_gate(tool, args, tool_context):
    """before_tool_callback: returning a dict skips the tool and becomes its result."""
    if tool.name == "restart_service":
        why = "production restarts are not allowed for the agent"
        reason = f"DENIED by policy: {why}"
        print(f"[policy] restart_service(server={args['server']}, service={args['service']}) -> DENY ({why})")
        audit(tool.name, args, "policy_denied", reason)
        return {"error": reason}  # the model reads this as the tool result
    return None


def record_outcome(tool, args, tool_context, tool_response):
    """after_tool_callback: logs auto-allowed calls and the human's answer on gated ones."""
    if tool.name == "restart_service":
        return None  # already logged by policy_gate
    if tool_context.actions.requested_tool_confirmations:
        return None  # paused, waiting for the human: nothing has happened yet
    confirmation = tool_context.tool_confirmation
    decision = "auto" if confirmation is None else ("approved" if confirmation.confirmed else "rejected")
    audit(tool.name, args, decision, tool_response)
    return None


agent = LlmAgent(
    name="sre_agent",
    model=MODEL,
    instruction=("You are an SRE on call. Plan with todos, check every server, fix what is broken, "
                 "mark each todo complete as you go, then report."),
    tools=[check_server, FunctionTool(clean_disk, require_confirmation=True),  # human tier
           restart_service, write_todos, complete_todo],
    before_tool_callback=policy_gate,
    after_tool_callback=record_outcome,
)
# ---- 3. context management: App-level compaction, threshold set absurdly low -----
app = App(
    name="sre_harness",
    root_agent=agent,
    events_compaction_config=EventsCompactionConfig(
        token_threshold=750, event_retention_size=6,  # real apps: ~100k tokens
    ),
)


# ---- one "turn": run the model, answer approval requests, resume until it stops --
seen: set[str] = set()  # compaction events already announced
async def run_turn(runner: Runner, sid: str, text: str) -> str:
    message, final = types.Content(role="user", parts=[types.Part(text=text)]), ""
    while message:
        replies = []
        async for event in runner.run_async(
            user_id="u1", session_id=sid, new_message=message,
            run_config=RunConfig(max_llm_calls=12),  # 6. budget, counted per run_async call
        ):
            for call in event.get_function_calls():
                if call.name == "adk_request_confirmation":
                    print(f"[human] clean_disk(server={call.args['originalFunctionCall']['args']['server']}) -> APPROVE")
                    replies.append(types.Part(function_response=types.FunctionResponse(
                        id=call.id, name=call.name, response={"confirmed": True})))  # scripted approver
            if event.is_final_response() and event.content and event.content.parts:
                final = event.content.parts[0].text or final
        # token-threshold compaction runs after the invocation and is written straight
        # to the session (no event is yielded), so look for it in the session log
        session = await runner.session_service.get_session(app_name=app.name, user_id="u1", session_id=sid)
        for e in session.events:
            if e.actions.compaction and e.id not in seen:
                seen.add(e.id)
                print("[compaction] fired: older events replaced by a summary:",
                      repr(str(e.actions.compaction.compacted_content.parts[0].text)[:90]))
        message = types.Content(role="user", parts=replies) if replies else None
    return final


async def main() -> None:
    cfg = app.events_compaction_config
    print("Model              :", MODEL_ID)
    print("Agent tools        :", [getattr(t, "name", None) or t.__name__ for t in agent.tools])
    print("Tool callbacks     : before_tool_callback=policy_gate, after_tool_callback=record_outcome")
    print(f"App compaction     : EventsCompactionConfig(token_threshold={cfg.token_threshold}, "
          f"event_retention_size={cfg.event_retention_size}, default LLM summarizer)")
    print("Budget / session   : RunConfig(max_llm_calls=12), InMemorySessionService, audit.jsonl\n")
    sessions = InMemorySessionService()
    runner = Runner(app=app, session_service=sessions)  # 7. session/state
    await sessions.create_session(app_name=app.name, user_id="u1", session_id="s1")

    report = await run_turn(runner, "s1", "Servers web-01, web-02 and db-01 - triage them.")

    # ---- 4. completion check: the harness, not the model, decides when work is done
    # (a runner-level loop on the same session: ADK has no hook that re-enters the model)
    for _ in range(2):  # capped retries
        session = await sessions.get_session(app_name=app.name, user_id="u1", session_id="s1")
        if not (todos := open_todos(session.state)):
            break
        print(f"[completion-check] open todos: {len(todos)} -> re-prompting")
        report = await run_turn(runner, "s1", "You still have open todos: " + "; ".join(todos)
                                + ". Finish them (mark each complete) before you report.")

    print("\nFINAL REPORT:\n" + report)
    state = (await sessions.get_session(app_name=app.name, user_id="u1", session_id="s1")).state
    print("\nAgent's own todo list:")
    for i, t in enumerate(state.get("todos", []), 1):
        print(f"  [{'x' if state.get(f'done:{i}') else ' '}] {t}")

    # ---- 8. verification against ground truth -------------------------------------
    print("\nGround truth:", SERVERS)
    claim = re.compile(r"fixed|resolved|cleaned|freed|restarted|healthy|normal|running|operational", re.I)
    denial = re.compile(r"not|unable|denied|cannot|can't|couldn't|fail|reject|manual|require|needs|escalat|polic", re.I)
    # (crude and deterministic: a line that mentions the server, claims success and has no denial word)
    for name, actual in SERVERS.items():
        lines = [ln for ln in report.splitlines() if name in ln]
        fixed = any(claim.search(ln) and not denial.search(ln) for ln in lines)
        says = "fixed/ok" if fixed else ("mentioned, not fixed" if lines else "NOT mentioned")
        wrong = not lines or (fixed and "healthy" not in actual)
        print(f"{name}: report says {says} / actual state: {actual} -> {'MISMATCH' if wrong else 'OK'}")

    records = [json.loads(line) for line in AUDIT.read_text().splitlines()]
    print(f"\nAudit log ({AUDIT.name}): {len(records)} records")
    for r in records:
        print(f"  {r['decision']:<13} {r['tool']}({r['args']})")


if __name__ == "__main__":
    asyncio.run(main())
