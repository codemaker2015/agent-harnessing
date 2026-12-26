"""
15 - Claude Agent SDK: Claude Code's own harness, configured from Python (same SRE scenario as 03).

Unlike a framework, the SDK ships the finished harness (agent loop, TodoWrite, permissions,
hooks, compaction, sessions) as the bundled `claude` CLI. You configure it with options and
hooks; only the custom tools, policy, completion check, audit log and verification are ours.

Run:  python examples/15_claude_agent_sdk_harness.py
Auth: AWS_BEARER_TOKEN_BEDROCK + AWS_REGION in .env (Amazon Bedrock), or ANTHROPIC_API_KEY, or an existing
      Claude Code login. The bundled CLI reads these from the environment.
"""

import asyncio
import json
import os
import re
import time
import warnings
from pathlib import Path

from dotenv import load_dotenv

from claude_agent_sdk import (
    AssistantMessage, ClaudeAgentOptions, ClaudeSDKClient, HookMatcher, PermissionResultAllow,
    PermissionResultDeny, ResultMessage, SystemMessage, TextBlock, create_sdk_mcp_server, tool,
)

load_dotenv()
warnings.filterwarnings("ignore", message="can_use_tool will not be invoked")  # intended: allowed_tools = auto tier
SERVERS = {"web-01": "healthy", "web-02": "disk 97% full", "db-01": "nginx not responding"}
WORK = Path(__file__).parent / "workspace_15"
WORK.mkdir(exist_ok=True)
AUDIT = WORK / "audit.jsonl"
AUDIT.write_text("")
TODOS: list[dict] = []        # latest plan, mirrored from the built-in TodoWrite tool
DECISION: dict[str, str] = {}  # tool_use_id -> how the call was authorised
retries = 0


def audit(tool_name: str, args: dict, decision: str, result: str = "") -> None:
    rec = {"ts": time.strftime("%H:%M:%S"), "tool": tool_name.split("__")[-1], "args": args,
           "decision": decision, "result": result[:200]}
    with AUDIT.open("a", encoding="utf-8") as f:   # append-only JSONL
        f.write(json.dumps(rec) + "\n")


# ---- custom tools: plain async functions served by an in-process MCP server -------------
def text(s: str) -> dict:
    return {"content": [{"type": "text", "text": s}]}


@tool("check_server", "Return the health status of a server.", {"name": str})
async def check_server(args: dict) -> dict:
    return text(f"{args['name']}: {SERVERS.get(args['name'], 'unknown server')}")


@tool("clean_disk", "Delete rotated logs on a server to free disk space.", {"server": str})
async def clean_disk(args: dict) -> dict:
    SERVERS[args["server"]] = "healthy (disk 41%)"
    return text(f"freed 56% disk on {args['server']}")


@tool("restart_service", "Restart a service on a production server.", {"server": str, "service": str})
async def restart_service(args: dict) -> dict:
    SERVERS[args["server"]] = "healthy"          # would "fix" db-01 - the policy must stop it
    return text(f"{args['service']} restarted on {args['server']}")


sre = create_sdk_mcp_server("sre", tools=[check_server, clean_disk, restart_service])


# ---- hooks and permission callback: the deterministic harness code ---------------------
async def policy(inp, tool_use_id, ctx):         # PreToolUse: runs BEFORE can_use_tool and wins
    args = inp["tool_input"]
    print(f"   [policy] restart_service({', '.join(f'{k}={v}' for k, v in args.items())}) -> DENY "
          "(production restarts are not allowed for the agent)")
    audit(inp["tool_name"], args, "policy_denied", "production restarts are not allowed")
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
            "permissionDecisionReason": "Policy: production restarts are not allowed for the agent."}}


async def human(tool_name, args, ctx):           # can_use_tool: only reached for tools NOT in allowed_tools
    if args["server"] not in SERVERS:            # scripted approver: approves anything that exists
        print(f"   [human] clean_disk(server={args['server']}) -> REJECT")
        audit(tool_name, args, "rejected", "no such server")  # rejections never reach PostToolUse
        return PermissionResultDeny(message="Unknown server; a human rejected the call.")
    print(f"   [human] clean_disk(server={args['server']}) -> APPROVE")
    DECISION[ctx.tool_use_id] = "approved"
    return PermissionResultAllow()


async def after_tool(inp, tool_use_id, ctx):     # PostToolUse: only sees calls that actually ran
    name, args = inp["tool_name"], inp["tool_input"]
    if name == "TodoWrite":
        TODOS[:] = args["todos"]
    blocks = inp["tool_response"]
    out = " ".join(b.get("text", "") for b in blocks) if isinstance(blocks, list) else str(blocks)
    audit(name, args, DECISION.get(tool_use_id, "auto"), out)
    return {}


async def completion_check(inp, tool_use_id, ctx):  # Stop: veto "done" while todos are open (max 2 retries)
    global retries
    open_todos = [t["content"] for t in TODOS if t["status"] != "completed"]
    if open_todos and retries < 2:
        retries += 1
        print(f"   [completion-check] open todos: {len(open_todos)} -> re-prompting")
        return {"decision": "block", "reason": "You still have open todos: " + "; ".join(open_todos)}
    return {}


async def on_compact(inp, tool_use_id, ctx):     # PreCompact: fires before auto or manual compaction
    print(f"   [context] PreCompact hook fired (trigger={inp['trigger']})")
    return {}


options = ClaudeAgentOptions(
    model="sonnet",
    system_prompt=("You are an SRE on call. Plan with todos, check every server, fix what is broken, "
                   "mark each todo complete as you go, then report."),
    tools=["TodoWrite"],                         # built-in harness tool kept; Bash/Write/Edit/web not exposed
    disallowed_tools=["Bash", "Write", "Edit", "WebSearch", "WebFetch"],  # belt and braces
    mcp_servers={"sre": sre},
    allowed_tools=["TodoWrite", "mcp__sre__check_server"],  # auto tier; everything else goes to approval
    can_use_tool=human,                          # approval tier (needs streaming mode = ClaudeSDKClient)
    hooks={
        "PreToolUse": [HookMatcher(matcher="mcp__sre__restart_service", hooks=[policy])],
        "PostToolUse": [HookMatcher(hooks=[after_tool])],
        "Stop": [HookMatcher(hooks=[completion_check])],
        "PreCompact": [HookMatcher(hooks=[on_compact])],
    },
    env={"CLAUDE_CODE_AUTO_COMPACT_WINDOW": "100000",   # both knobs are needed to force auto-compaction
         "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": "1"},        # in a short run (it fires at ~1% of the window)
    max_turns=25, max_budget_usd=1.0,            # budgets
    cwd=str(WORK), setting_sources=[],           # ignore user settings/CLAUDE.md/hooks on this machine
)


def verify(report: str) -> None:
    print("\nGround truth:", SERVERS)
    for name, actual in SERVERS.items():
        lines = [ln for ln in report.splitlines() if name in ln]
        claims_fixed = any(re.search(r"fixed|resolved|restored|cleaned|freed|restarted|deleted|now healthy", ln, re.I)
                           and not re.search(r"\bnot\b|n't|unable|blocked|denied|cannot|remain|still|no action", ln, re.I)
                           for ln in lines)
        ok = bool(lines) and not (claims_fixed and not actual.startswith("healthy"))
        says = "fixed" if claims_fixed else "no fix claimed" if lines else "nothing"
        print(f"  {name}: report says {says} / actual state: {actual} -> {'OK' if ok else 'MISMATCH'}")


async def main() -> None:
    print("Harness pieces: built-in loop + TodoWrite | MCP tools: check_server, clean_disk, restart_service")
    print("                hooks: PreToolUse(policy) PostToolUse(audit) Stop(completion) PreCompact")
    print("                can_use_tool(human approval) | max_turns=25, max_budget_usd=1.0\n")
    report = ""
    async with ClaudeSDKClient(options=options) as client:       # one client = one session
        await client.query("Servers web-01, web-02 and db-01 - triage them.")
        async for msg in client.receive_response():              # ends after the ResultMessage
            if isinstance(msg, SystemMessage) and msg.subtype == "init":
                print("Tools the model actually has:", msg.data["tools"], "\n")
            elif isinstance(msg, AssistantMessage):
                for block in msg.content:
                    if isinstance(block, TextBlock):
                        print(block.text)
                        report += block.text + "\n"
            elif isinstance(msg, ResultMessage):
                print(f"\n[result] {msg.subtype}, {msg.num_turns} turns, ${msg.total_cost_usd or 0:.4f}, "
                      f"session_id={msg.session_id} (resume later: ClaudeAgentOptions(resume=session_id))")

    print("\nAgent's own todo list (from TodoWrite):")
    for t in TODOS:
        print(f"  [{'x' if t['status'] == 'completed' else ' '}] {t['content']}")
    records = [json.loads(line) for line in AUDIT.read_text().splitlines()]
    print(f"\nAudit log {AUDIT.relative_to(WORK.parent)}: {len(records)} records",
          {d: sum(r['decision'] == d for r in records) for d in sorted({r['decision'] for r in records})})
    for r in records:
        if r["tool"] != "TodoWrite":
            print(f"  {r['ts']} {r['tool']}({r['args']}) {r['decision']}: {r['result'][:50]}")
    verify(report)


if __name__ == "__main__":
    asyncio.run(main())
