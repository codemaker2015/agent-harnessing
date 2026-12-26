"""
01 - A minimal agent harness from scratch (OpenAI gpt-4o, no framework).

Agent = Model + Harness. This file is everything that is *not* the model:

  1. Agent loop        - call model -> run tools -> feed results back -> repeat
  2. Tool registry     - Python functions -> JSON schemas the model can call
  3. Permission layer  - read tools run freely, writes are path-checked + approved
  4. Lifecycle hooks   - pre/post tool hooks (audit, veto, rewrite)
  5. Context mgmt      - naive compaction when the transcript grows too large
  6. Memory            - MEMORY.md injected into the system prompt
  7. Budgets           - max turns, so a confused agent cannot loop forever
  8. Session log       - append-only JSONL transcript (observability / replay)

Task: fix a bug in workspace/pricing.py so that the tests pass.
"""

import inspect
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
ROOT = Path(__file__).parent / "workspace_01"
MODEL = "gpt-4o"


# --------------------------------------------------------------------------- #
# 2. Tool registry: plain functions + a permission "kind"
# --------------------------------------------------------------------------- #
@dataclass
class Tool:
    fn: Callable[..., str]
    kind: str  # "read" | "write" | "execute"

    @property
    def name(self) -> str:
        return self.fn.__name__

    def schema(self) -> dict:
        params = inspect.signature(self.fn).parameters
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": inspect.getdoc(self.fn),
                "parameters": {
                    "type": "object",
                    "properties": {p: {"type": "string"} for p in params},
                    "required": list(params),
                },
            },
        }


def _safe(path: str) -> Path:
    p = (ROOT / path).resolve()
    if ROOT.resolve() not in p.parents and p != ROOT.resolve():
        raise PermissionError(f"{path} is outside the workspace")
    return p


def list_files(pattern: str) -> str:
    """List files in the workspace matching a glob pattern such as '*.py'."""
    return "\n".join(sorted(str(p.relative_to(ROOT)) for p in ROOT.glob(pattern))) or "(none)"


def read_file(path: str) -> str:
    """Read a text file from the workspace."""
    return _safe(path).read_text()


def write_file(path: str, content: str) -> str:
    """Overwrite a workspace file with the full new content."""
    _safe(path).write_text(content)
    return f"wrote {len(content)} chars to {path}"


def run_tests(path: str) -> str:
    """Run a Python test file from the workspace and return its output."""
    proc = subprocess.run([sys.executable, str(_safe(path))], cwd=ROOT,
                          capture_output=True, text=True, timeout=30)
    return f"exit={proc.returncode}\n{proc.stdout}{proc.stderr}"[-2000:]


TOOLS = {t.name: t for t in [Tool(list_files, "read"), Tool(read_file, "read"),
                             Tool(write_file, "write"), Tool(run_tests, "execute")]}


# --------------------------------------------------------------------------- #
# 3. Permission layer + 4. hooks
# --------------------------------------------------------------------------- #
def permission(tool: Tool, args: dict) -> tuple[bool, str]:
    if tool.kind == "read":
        return True, "read-only"
    if tool.kind == "write" and not args.get("path", "").endswith(".py"):
        return False, "policy: only .py files may be written"
    if tool.kind == "write" and Path(args.get("path", "")).name.lower().startswith("test_"):
        return False, "policy: the agent may not edit the tests"  # no 'cheating'
    return approve(tool, args)


def approve(tool: Tool, args: dict) -> tuple[bool, str]:
    # Swap this for input() / Slack / a ticket in a real system.
    print(f"    [approval] auto-approving {tool.name}({args.get('path', '')})")
    return True, "approved"


def pre_hook(name: str, args: dict) -> None:
    print(f"  -> {name}({', '.join(f'{k}={str(v)[:40]!r}' for k, v in args.items())})")


def post_hook(name: str, result: str) -> str:
    print(f"  <- {result.splitlines()[0][:90] if result else ''}")
    return result[:4000]  # truncate huge outputs before they hit the context


# --------------------------------------------------------------------------- #
# 5. Context management, 6. memory, 8. session log
# --------------------------------------------------------------------------- #
def compact(messages: list[dict], max_chars: int = 24_000, keep_last: int = 8) -> list[dict]:
    if sum(len(str(m.get("content", ""))) for m in messages) < max_chars:
        return messages
    head, tail = messages[:2], messages[-keep_last:]
    while tail and tail[0].get("role") == "tool":  # never orphan a tool result
        tail = tail[1:]
    note = {"role": "user", "content": f"[compacted {len(messages) - len(head) - len(tail)} earlier messages]"}
    return head + [note] + tail


def system_prompt() -> str:
    memory = ROOT / "MEMORY.md"
    mem = memory.read_text() if memory.exists() else "(empty)"
    return ("You are a careful coding agent working in a sandboxed workspace. "
            "Use tools to inspect, edit and verify. Always run the tests after a change "
            "and only finish when they pass.\n\n## Memory\n" + mem)


class SessionLog:
    def __init__(self, path: Path):
        self.f = path.open("a")

    def write(self, event: str, **data) -> None:
        self.f.write(json.dumps({"t": round(time.time(), 3), "event": event, **data}) + "\n")
        self.f.flush()


# --------------------------------------------------------------------------- #
# 1. The agent loop, with 7. a turn budget
# --------------------------------------------------------------------------- #
def run_agent(task: str, max_turns: int = 12) -> str:
    client, log = OpenAI(), SessionLog(ROOT / "session.jsonl")
    messages: list[dict] = [{"role": "system", "content": system_prompt()},
                            {"role": "user", "content": task}]
    log.write("user", content=task)
    for turn in range(1, max_turns + 1):
        messages = compact(messages)
        resp = client.chat.completions.create(model=MODEL, messages=messages,
                                              tools=[t.schema() for t in TOOLS.values()])
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        log.write("assistant", turn=turn, text=msg.content,
                  tool_calls=[c.function.name for c in msg.tool_calls or []],
                  tokens=resp.usage.total_tokens)
        if not msg.tool_calls:  # the model decided it is done
            return msg.content or ""
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            tool = TOOLS.get(call.function.name)
            pre_hook(call.function.name, args)
            if tool is None:
                result = f"ERROR: unknown tool {call.function.name}"
            else:
                ok, why = permission(tool, args)
                try:
                    result = tool.fn(**args) if ok else f"DENIED: {why}"
                except Exception as exc:  # errors become observations, not crashes
                    result = f"ERROR: {type(exc).__name__}: {exc}"
            result = post_hook(call.function.name, result)
            log.write("tool", name=call.function.name, args=args, result=result[:500])
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return "Stopped: turn budget exhausted."


# --------------------------------------------------------------------------- #
def make_workspace() -> None:
    ROOT.mkdir(exist_ok=True)
    (ROOT / "session.jsonl").unlink(missing_ok=True)
    (ROOT / "pricing.py").write_text(
        "def apply_discount(price: float, percent: float) -> float:\n"
        "    \"\"\"Return price after a percentage discount, never below zero.\"\"\"\n"
        "    return round(price - price * percent, 2)\n"
    )
    (ROOT / "test_pricing.py").write_text(
        "from pricing import apply_discount\n\n"
        "assert apply_discount(100, 10) == 90.0, apply_discount(100, 10)\n"
        "assert apply_discount(59.99, 0) == 59.99\n"
        "assert apply_discount(10, 150) == 0.0, 'must clamp at zero'\n"
        "print('ALL TESTS PASSED')\n"
    )
    (ROOT / "MEMORY.md").write_text("- Discounts in this codebase are expressed as whole percents (10 means 10%).\n")


if __name__ == "__main__":
    make_workspace()
    answer = run_agent("The pricing tests are failing. Find and fix the bug in pricing.py.")
    print("\nFINAL ANSWER:\n" + answer)
    print("\nVerification (harness re-runs tests itself):", run_tests("test_pricing.py").splitlines()[-1])
    print("Session log:", sum(1 for _ in open(ROOT / "session.jsonl")), "events in", ROOT / "session.jsonl")
