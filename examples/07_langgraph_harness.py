"""
07 - LangGraph / LangChain 1.x: assembling a harness from middleware.

`create_agent` is a loop; every harness layer is a middleware you add to it:
planning (TodoListMiddleware), human approval (HumanInTheLoopMiddleware),
compaction (SummarizationMiddleware), budgets (Model/ToolCallLimitMiddleware),
state (checkpointer). Policy-deny, audit log and the completion check are small
custom middleware (DIY). Same SRE scenario as example 03.

Run:  python examples/07_langgraph_harness.py
"""

import json
import re
import time
from pathlib import Path
from typing import NotRequired

from dotenv import load_dotenv
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (HumanInTheLoopMiddleware, ModelCallLimitMiddleware, SummarizationMiddleware,
                                         TodoListMiddleware, ToolCallLimitMiddleware, after_model, wrap_tool_call)
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

load_dotenv()
llm = ChatOpenAI(model="gpt-4o")
SERVERS = {"web-01": "healthy", "web-02": "disk 97% full", "db-01": "nginx not responding"}  # ground truth
ORIGINAL = dict(SERVERS)
AUDIT = Path(__file__).parent / "workspace_07" / "audit.jsonl"
AUDIT.parent.mkdir(exist_ok=True)
AUDIT.write_text("")


def log(tool: str, args: dict, decision: str, result: str = "") -> None:
    """Append-only audit record, written where the decision is made (denials never reach 'after tool' hooks)."""
    rec = {"ts": time.strftime("%H:%M:%S"), "tool": tool, "args": args, "decision": decision, "result": result[:200]}
    with AUDIT.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


# ---- tools: plain functions (write_todos comes from TodoListMiddleware) ----------
def check_server(name: str) -> str:
    """Return the health status of a server."""
    return f"{name}: {SERVERS.get(name, 'unknown server')}"


def clean_disk(server: str) -> str:
    """Delete rotated logs on a server to free disk space."""
    SERVERS[server] = "healthy (disk 41%)"
    return f"freed 56% disk on {server}"


def restart_service(server: str, service: str) -> str:
    """Restart a service on a production server."""
    return f"{service} restarted on {server}"


# ---- layer: policy gate + audit (DIY): wraps every tool call that reaches the tool node ----
NEEDS_HUMAN = {"clean_disk"}  # gated by HumanInTheLoopMiddleware *before* this runs


@wrap_tool_call
def policy_and_audit(request, handler):
    call = request.tool_call
    name, args = call["name"], call["args"]
    if name == "restart_service":  # deterministic policy: code decides, the human never sees it
        reason = "production restarts are not allowed for the agent"
        print(f"   [policy] {name}({', '.join(f'{k}={v!r}' for k, v in args.items())}) -> DENY ({reason})")
        log(name, args, "policy_denied", reason)
        return ToolMessage(f"DENIED by policy: {reason}", tool_call_id=call["id"], name=name, status="error")
    result = handler(request)
    text = result.update["messages"][0].content if isinstance(result, Command) else result.content  # write_todos -> Command
    log(name, args, "approved" if name in NEEDS_HUMAN else "auto", text)
    return result


# ---- layer: completion check (DIY): the harness, not the model, decides when work is done ----
class NudgeState(AgentState):
    nudges: NotRequired[int]  # kept in graph state: counting nudge *messages* breaks once compaction removes them


@after_model(state_schema=NudgeState, can_jump_to=["model"])
def completion_check(state, runtime):
    if state["messages"][-1].tool_calls:  # still working
        return None
    open_todos = [t["content"] for t in state.get("todos", []) if t["status"] != "completed"]
    nudges = state.get("nudges", 0)
    if not open_todos or nudges >= 2:  # cap: 2 re-prompts, then accept the answer
        return None
    print(f"   [completion-check] open todos: {len(open_todos)} -> re-prompting")
    nudge = HumanMessage(f"You still have open todos: {open_todos}. Close each one: do it, or if you are not allowed "
                         "to, mark it completed with 'BLOCKED:' in its text. Then give a COMPLETE final report "
                         "covering every server: what you found, what you did, what is still broken.")
    return {"messages": [nudge], "nudges": nudges + 1, "jump_to": "model"}


# ---- layer: compaction, deliberately low trigger; the summarizer hook lets us see it fire ----
def summarize(messages) -> str:
    print(f"   [compaction] summarising {len(messages)} old messages")
    text = "\n".join(f"{m.type}: {str(m.content)[:300]}" for m in messages)
    return llm.invoke(f"Summarise this SRE session concisely, keep server states and decisions:\n{text}").content


MIDDLEWARE = [
    TodoListMiddleware(),                                                                       # planning
    SummarizationMiddleware(model=llm, trigger=("messages", 9), keep=("messages", 4), summarizer=summarize),
    ModelCallLimitMiddleware(run_limit=20, exit_behavior="end"),                                # budget: model calls
    ToolCallLimitMiddleware(run_limit=15, exit_behavior="end"),                                 # budget: tool calls
    HumanInTheLoopMiddleware(interrupt_on={"clean_disk": True}),                                # approval tier
    policy_and_audit,                                                                           # policy tier + audit
    completion_check,                                                                           # verification loop
]
agent = create_agent(
    llm,
    tools=[check_server, clean_disk, restart_service],
    system_prompt=("You are an SRE on call. Plan with todos, check every server, fix what is broken, "
                   "mark each todo complete as you go, then report."),
    middleware=MIDDLEWARE,
    checkpointer=InMemorySaver(),                                                               # resumable state
)
print("Harness layers:", [type(m).__name__ for m in MIDDLEWARE], "+ InMemorySaver\n")


def human(action: dict) -> dict:
    """Stand-in for a real approval UI; every approval is logged here (rejections never reach the tool node)."""
    name, args = action["name"], action["args"]
    print(f"   [human] {name}(server={args['server']!r}) -> APPROVE")
    return {"type": "approve"}


config = {"configurable": {"thread_id": "sre-1"}, "recursion_limit": 100}  # recursion_limit = graph-step budget
result = agent.invoke({"messages": [("user", "Servers web-01, web-02 and db-01 - triage them.")]}, config, version="v2")
while result.interrupts:  # the graph is paused (checkpointed) waiting for a human decision
    actions = result.interrupts[0].value["action_requests"]
    result = agent.invoke(Command(resume={"decisions": [human(a) for a in actions]}), config, version="v2")

report = result.value["messages"][-1].content
print("\nFINAL REPORT:\n" + report)
print("\nAgent's own todo list:")
for t in result.value.get("todos", []):
    print(f"  [{'x' if t['status'] == 'completed' else ' '}] {t['content']}")

# ---- verification against ground truth ----
print(f"\nGround truth: {SERVERS}")
NEG = r"\b(not|unable|denied|couldn't|cannot|can't|blocked|policy|failed|rejected|remains|unresolved)\b"
FIX = r"\b(fixed|resolved|cleaned|freed|restarted|cleared)\b"
segments: dict[str, list[str]] = {n: [] for n in SERVERS}  # report lines grouped under the server they talk about
current: list[str] = []
for line in report.splitlines():
    current = [n for n in SERVERS if n in line.lower()] or current
    for n in current:
        segments[n].append(line)
for name, lines in segments.items():
    claims_fixed = any(re.search(FIX, l, re.I) and not re.search(NEG, l, re.I) for l in lines)
    really_fixed = SERVERS[name] != ORIGINAL[name]
    ok = bool(lines) and claims_fixed == really_fixed
    print(f"{name}: report says {'fixed' if claims_fixed else 'not fixed'} / actual state: {SERVERS[name]} -> "
          f"{'OK' if ok else 'MISMATCH'}")

print(f"\nAudit log ({AUDIT.name}):")
for line in AUDIT.read_text().splitlines():
    r = json.loads(line)
    print(f"  {r['ts']} {r['tool']:<15} {r['decision']:<14} {r['result'][:60]}")
