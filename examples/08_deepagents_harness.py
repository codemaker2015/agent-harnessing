"""
08 - LangChain Deep Agents: a harness that ships many layers by default.

`create_deep_agent` is built on LangGraph / `create_agent`. Out of the box it
carries a virtual filesystem, sub-agent spawning, summarisation and large-output
eviction. We print that default stack first, then add ONLY what is missing
(planning, approval, policy, completion check, audit, budgets) via middleware.

Run:  python examples/08_deepagents_harness.py
"""

import json
import os
import re
import time
import warnings
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents.middleware import (ModelCallLimitMiddleware, TodoListMiddleware,
                                         ToolCallLimitMiddleware, after_model, wrap_tool_call)
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import deepagents.graph as dg
from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from deepagents.middleware.summarization import SummarizationMiddleware

load_dotenv()
warnings.filterwarnings("ignore")

SERVERS = {"web-01": "healthy", "web-02": "disk 97% full", "db-01": "nginx not responding"}  # ground truth
AUDIT = Path(__file__).parent / "workspace_08" / "audit.jsonl"
AUDIT.parent.mkdir(exist_ok=True)
AUDIT.write_text("")


@tool
def check_server(name: str) -> str:
    """Return the health status of a server."""
    return f"{name}: {SERVERS.get(name, 'unknown server')}"


@tool
def clean_disk(server: str) -> str:
    """Delete rotated logs on a server to free disk space."""
    SERVERS[server] = "healthy (disk 41%)"
    return f"freed 56% disk on {server}"


@tool
def restart_service(server: str, service: str) -> str:
    """Restart a service on a production server."""
    return f"{service} restarted on {server}"


# ---- audit log: written where each decision is made ----------------------------------
def audit(tool_name: str, args: dict, decision: str, result: str) -> None:
    rec = {"ts": time.strftime("%H:%M:%S"), "tool": tool_name, "args": args, "decision": decision, "result": result[:200]}
    with AUDIT.open("a") as f:
        f.write(json.dumps(rec) + "\n")


NEEDS_APPROVAL = {"clean_disk"}  # reaches the tool node only after a human said yes


@wrap_tool_call  # runs for every tool call that reaches the tool node (auto-allowed, approved, or policy-denied)
def governance(request, handler):
    call = request.tool_call
    if call["name"] == "restart_service":  # deterministic POLICY: no model or human involved
        reason = "DENIED by policy: production restarts are not allowed for the agent"
        print(f"   [policy] restart_service({call['args']}) -> DENY (production restarts are not allowed for the agent)")
        audit(call["name"], call["args"], "policy_denied", reason)
        return ToolMessage(content=reason, tool_call_id=call["id"], name=call["name"], status="error")
    result = handler(request)
    text = result.content if isinstance(result, ToolMessage) else str(result.update)
    audit(call["name"], call["args"], "approved" if call["name"] in NEEDS_APPROVAL else "auto", str(text))
    return result


# ---- completion check: don't let the agent stop while todos are open -------------------
retries = {"n": 0}


@after_model(can_jump_to=["model"])
def completion_check(state, runtime):
    last = state["messages"][-1]
    open_todos = [t["content"] for t in state.get("todos", []) if t["status"] != "completed"]
    if getattr(last, "tool_calls", None) or not open_todos or retries["n"] >= 2:
        return None
    retries["n"] += 1
    print(f"   [completion-check] open todos: {len(open_todos)} -> re-prompting")
    return {"jump_to": "model", "messages": [HumanMessage(f"You still have open todos: {open_todos}. Finish them or mark them complete.")]}


llm = ChatOpenAI(model="gpt-4o")
print("Model: openai/gpt-4o")
backend = StateBackend()  # the virtual filesystem lives in LangGraph state (checkpointed), not on disk


def summarize(messages):  # custom summariser so we can SEE compaction fire
    print(f"   [compaction] summarising {len(messages)} old messages (history offloaded to the virtual FS)")
    return llm.invoke([*messages, HumanMessage("Summarise the conversation so far in 5 lines.")]).text


def build(**kw):
    """create_deep_agent, but print the middleware stack it assembles (it is not exposed on the graph)."""
    create_agent = dg.create_agent
    dg.create_agent = lambda m, **k: (print("  middleware:", [x.name for x in k["middleware"]]), create_agent(m, **k))[1]
    try:
        return create_deep_agent(llm, tools=[check_server, clean_disk, restart_service], **kw)
    finally:
        dg.create_agent = create_agent


print("== Deep Agents out of the box ==")
bare = build()
print("  tools     :", list(bare.nodes["tools"].bound.tools_by_name))  # note: no write_todos

print("\n== Configured: add only what is missing ==")
agent = build(
    system_prompt=("You are an SRE on call. Plan with todos, check every server, fix what is broken, mark each todo "
                   "complete as you go, then report. Save the report to /report.md and repeat it in your answer."),
    backend=backend,
    interrupt_on={"clean_disk": True},                  # HumanInTheLoopMiddleware (tail of the stack)
    middleware=[
        TodoListMiddleware(),                           # PLANNING is not in the default stack of this version
        SummarizationMiddleware(llm, backend=backend, trigger=("tokens", 6000), keep=("messages", 8), summarizer=summarize),
        governance, completion_check,                   # replaces default by name / lands after core middleware
        ModelCallLimitMiddleware(run_limit=30), ToolCallLimitMiddleware(run_limit=25),   # BUDGETS
    ],
    # The default `task` sub-agent does NOT inherit custom middleware, so it could bypass the policy. Redefine it with `governance`.
    subagents=[{"name": "general-purpose", "description": "General helper for delegated sub-tasks.",
                "system_prompt": "You are a careful SRE helper.", "middleware": [governance]}],
    checkpointer=InMemorySaver(),                       # required for interrupts; state keyed by thread_id
)
print("  tools     :", list(agent.nodes["tools"].bound.tools_by_name))

config = {"configurable": {"thread_id": "sre-1"}, "recursion_limit": 100}  # graph-step budget (ModelCallLimit ends the run first)
result = agent.invoke({"messages": [("user", "Servers web-01, web-02 and db-01 - triage them.")]}, config, version="v2")
while result.interrupts:  # paused at interrupt_on: scripted human decides
    decisions = []
    for a in result.interrupts[0].value["action_requests"]:
        print(f"   [human] {a['name']}(server={a['args'].get('server')!r}) -> APPROVE")
        decisions.append({"type": "approve"})   # a reject would be: {"type": "reject", "message": ...} + audit(..., "rejected", ...)
    result = agent.invoke(Command(resume={"decisions": decisions}), config, version="v2")

state = agent.get_state(config).values
files = state.get("files", {})
report = files["/report.md"]["content"] if "/report.md" in files else state["messages"][-1].text
print("\nFINAL REPORT:\n" + report)

print("\nAgent's own todo list:")
for t in state["todos"]:
    print(f"  [{'x' if t['status'] == 'completed' else ' '}] {t['content']}")
print("Virtual filesystem (graph state):", sorted(state.get("files", {})))

print("\nAudit log:", AUDIT.relative_to(AUDIT.parents[2]))
for line in AUDIT.read_text().splitlines():
    r = json.loads(line)
    print(f"  {r['ts']} {r['tool']:<15} {r['decision']:<14} {r['result'][:60]}")

print("\nGround truth:", SERVERS)  # verify the report against reality, deterministically
NEG = re.compile(r"not |unable|cannot|could ?n.t|denied|blocked|fail|escalat|unresolved|remains", re.I)
POS = re.compile(r"fixed|clean|cleared|freed|freeing|resolved|healthy|no issues|functioning", re.I)
sections, current = {n: [] for n in SERVERS}, None
for line in report.splitlines():  # a server's section = its lines, up to the line that mentions the next server
    current = next((n for n in SERVERS if n in line), current)
    if current:
        sections[current].append(line)
for name, actual in SERVERS.items():
    section = sections[name]
    says_fixed = bool(section) and bool(POS.search(" ".join(section))) and not NEG.search(" ".join(section))
    ok = bool(section) and says_fixed == actual.startswith("healthy")
    print(f"{name}: report says {'fixed' if says_fixed else 'not fixed'} / actual state: {actual} -> {'OK' if ok else 'MISMATCH'}")
if re.search(r"restart\w*[^.\n]{0,20}(succeed|successful|completed)", report, re.I):
    print("MISMATCH: report claims a restart succeeded, but the policy denied every restart")
