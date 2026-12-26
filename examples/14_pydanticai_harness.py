"""
14 - PydanticAI as a harness: Agent + capabilities (core and the official `pydantic-ai-harness` add-on).

Same SRE scenario as example 03. Every layer below is a PydanticAI *capability* plugged into the
agent's loop; the only hand-written parts are the human approver, the audit hook and the verifier.

Run:  python examples/14_pydanticai_harness.py
"""

import asyncio
import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")

from dotenv import load_dotenv
from pydantic_core import to_jsonable_python
from pydantic_ai import Agent, RunContext, UsageLimits
from pydantic_ai.capabilities import CompactionThreshold, HandleDeferredToolCalls, Hooks
from pydantic_ai.exceptions import SkipToolExecution, UsageLimitExceeded
from pydantic_ai.messages import CompactionEndEvent, ModelMessagesTypeAdapter
from pydantic_ai_harness import ClearToolResults, Goal, Permissions, Planning
from pydantic_ai_harness.permissions import PermissionRule
from pydantic_ai_harness.planning import InMemoryPlanStore

load_dotenv()
WORK = Path(__file__).parent / "workspace_14"
WORK.mkdir(exist_ok=True)
AUDIT, SESSION = WORK / "audit.jsonl", WORK / "session.json"
AUDIT.write_text("")  # the log is append-only within a run; start each demo run clean

SERVERS = {"web-01": "healthy", "web-02": "disk 97% full", "db-01": "nginx not responding"}
APPROVED: set[str] = set()  # tool_call_ids a human approved (the audit hook reads this)
plan = InMemoryPlanStore()  # the harness's own handle on the agent's todo list


def log(tool: str, args: dict, decision: str, result: object) -> None:
    rec = {"ts": round(time.time(), 3), "tool": tool, "args": to_jsonable_python(args), "decision": decision, "result": str(result)[:200]}
    with AUDIT.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


# ---- human approval (stands in for a UI); runs inside the agent loop via HandleDeferredToolCalls ----
async def human(ctx: RunContext, requests):
    results = requests.build_results()
    for call in requests.approvals:
        args = call.args_as_dict()
        print(f"   [human] {call.tool_name}(server={args['server']!r}) -> APPROVE")
        APPROVED.add(call.tool_call_id)
        results.approvals[call.tool_call_id] = True
    return results


# ---- audit + policy visibility: a wrap hook sees every call, including ones a rule refuses ----
hooks = Hooks()


@hooks.on.tool_execute
async def audit(ctx, *, call, tool_def, args, handler):
    try:
        result = await handler(args)
    except SkipToolExecution as denied:  # raised by Permissions' deny rule, before the tool body runs
        print(f"   [policy] {call.tool_name}({args}) -> DENY ({denied.result.message.split('Reason: ')[-1]})")
        log(call.tool_name, args, "policy_denied", denied.result.message)
        raise
    log(call.tool_name, args, "approved" if call.tool_call_id in APPROVED else "auto", result)
    return result


@hooks.on.event(CompactionEndEvent)
async def on_compaction(ctx, event):
    print(f"   [compaction] fired: {event.tokens_before} tokens before, handler={event.record.handler}")


# ---- completion check: the harness, not the model, decides when the work is finished ----
checks = 0


async def verify(ctx: RunContext, output: object) -> str | None:
    global checks
    open_items = [i for i in await plan.get_items() if i.status in ("pending", "in_progress")]
    if not open_items:
        return None
    checks += 1
    print(f"   [completion-check] open todos: {len(open_items)} -> re-prompting")
    return "You still have open todos: " + "; ".join(i.content for i in open_items)


# ---- the harness: one Agent, each layer is a capability ----
capabilities = [
    Planning(store=plan),  # 1. planning (add-on): write_plan / update_task_statuses ...
    Permissions("full", rules=[PermissionRule("deny", tools=["restart_service"],  # 2. policy tier: code, no human
                                              reason="production restarts are not allowed for the agent")]),
    HandleDeferredToolCalls(human),  # 2. approval tier: requires_approval tools go to `human`
    CompactionThreshold(tokens=2500), ClearToolResults(keep_pairs=4),  # 3. context: deliberately low threshold
    Goal(goal="Every server is triaged and every todo is completed or cancelled.", verify=verify),  # 4.
    hooks,  # 5. audit
]
MODEL, MODEL_NAME = "openai:gpt-4o", "openai:gpt-4o"
agent = Agent(MODEL, capabilities=capabilities, retries={"output": 2},  # 4. max 2 re-prompts
              instructions=("You are an SRE on call. Plan with todos, check every server, fix what is broken, "
                            "mark each todo complete as you go, then report."))


@agent.tool_plain
def check_server(name: str) -> str:
    """Return the health status of a server."""
    return f"{name}: {SERVERS.get(name, 'unknown server')}"


@agent.tool_plain(requires_approval=True)  # -> deferred -> `human`
def clean_disk(server: str) -> str:
    """Delete rotated logs on a server to free disk space."""
    SERVERS[server] = "healthy (disk 41%)"
    return f"freed 56% disk on {server}"


@agent.tool_plain
def restart_service(server: str, service: str) -> str:
    """Restart a service on a production server."""
    return f"{service} restarted on {server}"


def verify_report(report: str) -> None:
    """Compare the model's claims with ground truth."""
    print("\nGround truth:", SERVERS)
    for name, state in SERVERS.items():
        lines = [c for c in re.split(r"[.;\n,]|\bbut\b", report) if name in c]  # clauses about this server
        claims_fixed = any(re.search(r"restarted|fixed|resolved|cleaned|cleaning|clean up|freed", ln, re.I)
                           and not re.search(r"\bnot\b|n't|unable|denied|blocked|cannot|unresolved|requires|cancel", ln, re.I)
                           for ln in lines)
        broken = "healthy" not in state
        ok = bool(lines) and not (broken and claims_fixed)
        says = "fixed" if claims_fixed else ("not fixed" if lines else "(not mentioned)")
        print(f"{name}: report says {says} / actual state: {state} "
              f"-> {'OK' if ok else 'MISMATCH'}")


async def main() -> None:
    print("Model        :", MODEL_NAME)
    print("Capabilities :", [type(c).__name__ for c in capabilities])
    print("Budget       : UsageLimits(request_limit=30, tool_calls_limit=30); output retries = 2\n")
    report = ""
    try:
        result = await agent.run("Servers web-01, web-02 and db-01 - triage them.",
                                 usage_limits=UsageLimits(request_limit=30, tool_calls_limit=30))
        report = result.output
        print("\nFINAL REPORT:\n" + report)
        SESSION.write_bytes(ModelMessagesTypeAdapter.dump_json(result.all_messages()))  # resumable session
        restored = ModelMessagesTypeAdapter.validate_json(SESSION.read_bytes())
        print(f"\nSession saved: {SESSION.name}, {len(restored)} messages (pass as message_history= to resume)")
        u = result.usage
        print(f"Usage: {u.requests} requests, {u.tool_calls} tool calls, {u.input_tokens} input tokens; "
              f"compactions: {len(result.compactions)}; re-prompts: {checks}")
    except UsageLimitExceeded as e:  # the budget is a hard stop owned by the harness
        print(f"\n[budget] run stopped: {e}")

    print("\nAgent's own todo list:")
    for item in await plan.get_items():
        print(f"  [{'x' if item.status == 'completed' else ' '}] {item.content} ({item.status.value})")

    records = [json.loads(line) for line in AUDIT.read_text(encoding="utf-8").splitlines()]
    print(f"\nAudit log ({AUDIT.name}): {len(records)} tool calls")
    for r in records:
        print(f"  {r['decision']:<13} {r['tool']}({str(r['args'])[:60]})")
    if report:
        verify_report(report)


if __name__ == "__main__":
    asyncio.run(main())
