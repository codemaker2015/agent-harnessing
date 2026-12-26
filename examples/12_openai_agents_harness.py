"""
12 - OpenAI Agents SDK as a HARNESS: the SRE scenario with every layer assembled.

Layers: todo planning (run context), approval tiers (needs_approval + tool input
guardrail), compaction (OpenAIResponsesCompactionSession), completion check (re-run
loop), JSONL audit log, budgets (max_turns), session persistence, ground-truth check.

Run:  python examples/12_openai_agents_harness.py
"""

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from agents import (Agent, RunConfig, RunContextWrapper, RunHooks, Runner, SQLiteSession,
                    ToolGuardrailFunctionOutput, ToolInputGuardrailData, function_tool,
                    set_tracing_disabled, tool_input_guardrail)
from agents.memory import OpenAIResponsesCompactionSession

load_dotenv()
set_tracing_disabled(True)

SERVERS = {"web-01": "healthy", "web-02": "disk 97% full", "db-01": "nginx not responding"}
AUDIT = Path(__file__).parent / "workspace_12" / "audit.jsonl"
AUDIT.parent.mkdir(exist_ok=True)
AUDIT.write_text("")
MAX_TURNS, MAX_TOOL_CALLS, MAX_RETRIES = 12, 20, 2


@dataclass
class Ctx:                       # the run context = the harness's state, shared by all hooks and tools
    todos: list[dict] = field(default_factory=list)
    approved: set[str] = field(default_factory=set)   # call_ids a human approved
    tool_calls: int = 0

    def open_todos(self) -> list[str]:
        return [f"{i}. {t['title']}" for i, t in enumerate(self.todos) if not t["done"]]


def audit(tool: str, args, decision: str, result) -> None:
    """Append-only log, written where the decision is made (hooks never see denials)."""
    rec = {"ts": time.strftime("%H:%M:%S"), "tool": tool, "args": args, "decision": decision,
           "result": str(result)[:200]}
    with AUDIT.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


# --- policy: a tool INPUT GUARDRAIL runs before the tool; reject_content becomes the tool result
@tool_input_guardrail
def policy(data: ToolInputGuardrailData) -> ToolGuardrailFunctionOutput:
    ctx, name, args = data.context.context, data.context.tool_name, data.context.tool_arguments
    ctx.tool_calls += 1
    if ctx.tool_calls > MAX_TOOL_CALLS:                # DIY: the SDK has max_turns but no tool-call cap
        return ToolGuardrailFunctionOutput.reject_content("Tool-call budget exhausted.")
    if name == "restart_service":
        reason = "DENIED by policy: production restarts are not allowed for the agent."
        print(f"   [policy] {name}({args}) -> DENY (production restarts are not allowed for the agent)")
        audit(name, json.loads(args), "policy_denied", reason)
        return ToolGuardrailFunctionOutput.reject_content(reason)
    return ToolGuardrailFunctionOutput.allow()


@function_tool(tool_input_guardrails=[policy])
def check_server(name: str) -> str:
    """Return the health status of a server."""
    return f"{name}: {SERVERS.get(name, 'unknown server')}"


@function_tool(tool_input_guardrails=[policy], needs_approval=True)   # human tier: the run pauses
def clean_disk(server: str) -> str:
    """Delete rotated logs on a server to free disk space."""
    SERVERS[server] = "healthy (disk 41%)"
    return f"freed 56% disk on {server}"


@function_tool(tool_input_guardrails=[policy])   # never reaches a human: the policy above blocks it
def restart_service(server: str, service: str) -> str:
    """Restart a service on a production server."""
    return f"{service} restarted on {server}"


# --- planning: todo tools backed by the run context (DIY: the SDK ships no todo tool)
@function_tool
def write_todos(ctx: RunContextWrapper[Ctx], titles: list[str]) -> str:
    """Replace the todo list with these titles."""
    ctx.context.todos = [{"title": t, "done": False} for t in titles]
    return "todos: " + "; ".join(f"{i}. {t}" for i, t in enumerate(titles))


@function_tool
def complete_todo(ctx: RunContextWrapper[Ctx], index: int) -> str:
    """Mark the todo with this index as complete."""
    ctx.context.todos[index]["done"] = True
    return f"completed todo {index}; open: {ctx.context.open_todos()}"


class AuditHooks(RunHooks):
    """Fires only for tools that actually ran (auto or approved)."""

    async def on_tool_end(self, context, agent, tool, result) -> None:
        ctx = context.context
        decision = "approved" if context.tool_call_id in ctx.approved else "auto"
        audit(tool.name, json.loads(context.tool_arguments), decision, result)


def scripted_human(item) -> bool:
    print(f"   [human] {item.tool_name}(server={json.loads(item.arguments)['server']}) -> APPROVE")
    return True


def make_session() -> OpenAIResponsesCompactionSession:
    def should_compact(info: dict) -> bool:             # deliberately low threshold (default is 10)
        fire = len(info["compaction_candidate_items"]) >= 6
        if fire:
            print("   [compaction] history over 6 items -> responses.compact")
        return fire
    return OpenAIResponsesCompactionSession(
        "sre-run", SQLiteSession("sre-run"),            # in-memory; pass db_path= for a file-backed one
        model="gpt-4o", should_trigger_compaction=should_compact)


async def run_until_resolved(agent, prompt, session, ctx):
    """One Runner.run, resolving approval interruptions (human tier) until the model stops."""
    kw = dict(session=session, context=ctx, hooks=AuditHooks(), max_turns=MAX_TURNS)
    result = await Runner.run(agent, prompt, **kw)
    while result.interruptions:
        state = result.to_state()
        for item in result.interruptions:
            if scripted_human(item):
                ctx.approved.add(item.call_id)
                state.approve(item)
            else:
                audit(item.tool_name, json.loads(item.arguments), "rejected", "human said no")
                state.reject(item, rejection_message="Rejected by human.")
        result = await Runner.run(agent, state, **kw)
    return result


async def main() -> None:
    agent = Agent[Ctx](
        name="sre-agent", model="gpt-4o",
        instructions=("You are an SRE on call. Plan with todos, check every server, fix what is broken, "
                      "mark each todo complete as you go, then report."),
        tools=[write_todos, complete_todo, check_server, clean_disk, restart_service])
    session, ctx = make_session(), Ctx()
    print("Harness layers  : Agent(tools=5), tool_input_guardrails=[policy], needs_approval on clean_disk,")
    print(f"                  {type(session).__name__}(SQLiteSession), RunHooks=AuditHooks, "
          f"max_turns={MAX_TURNS}, Ctx(todos), completion-check retries={MAX_RETRIES}\n")

    result = await run_until_resolved(agent, "Servers web-01, web-02 and db-01 - triage them.", session, ctx)
    for _ in range(MAX_RETRIES):                         # completion check: the harness decides "done"
        if not ctx.open_todos():
            break
        print(f"   [completion-check] open todos: {len(ctx.open_todos())} -> re-prompting")
        nudge = f"You still have open todos: {ctx.open_todos()}. Do the work, call complete_todo(index), then report."
        result = await run_until_resolved(agent, nudge, session, ctx)
    if ctx.open_todos():
        print(f"   [completion-check] retries exhausted, {len(ctx.open_todos())} todos still open")
    report = result.final_output
    print("\nFINAL REPORT:\n" + report)

    print("\nAgent's own todo list:")
    for t in ctx.todos:
        print(f"  [{'x' if t['done'] else ' '}] {t['title']}")

    print(f"\nAudit log ({AUDIT.name}):")
    for line in AUDIT.read_text().splitlines():
        r = json.loads(line)
        print(f"  {r['ts']} {r['decision']:<13} {r['tool']}({r['args']}) -> {r['result'][:60]}")

    print("\nGround truth:", SERVERS)                    # verification: trust the world, not the report
    for name, state in SERVERS.items():
        lines = [b.lower() for b in re.split(r"\n\s*\n", report) if name in b]   # one block per server
        claims_fixed = any(re.search(r"restarted|fixed|resolved|now healthy", l)
                           and not re.search(r"not|n't|unable|denied|cannot|blocked|fail", l) for l in lines)
        broken = not state.startswith("healthy")
        verdict = "MISMATCH" if (not lines or (claims_fixed and broken)) else "OK"
        says = "claims fixed" if claims_fixed else "mentions it" if lines else "is silent"
        print(f"  {name}: report {says} / actual state: {state} -> {verdict}")


if __name__ == "__main__":
    asyncio.run(main())
