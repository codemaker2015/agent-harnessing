"""Deterministic harness code that wraps every tool call: policy, approvals, audit."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

from agent_framework import FunctionInvocationContext, function_middleware

AUDIT_LOG = Path(__file__).resolve().parent.parent / "output" / "audit.jsonl"

_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex|truncate)\b", re.I)


def check_sql(query: str) -> str | None:
    """Return a reason to block the query, or None if it is an allowed read-only SELECT."""
    stripped = re.sub(r"--[^\n]*|/\*.*?\*/", " ", query, flags=re.S).strip().rstrip(";").strip()
    if ";" in stripped:
        return "multiple statements are not allowed"
    if not re.match(r"^(select|with)\b", stripped, re.I):
        return "only SELECT / WITH queries are allowed"
    if m := _FORBIDDEN.search(stripped):
        return f"forbidden keyword '{m.group(1).upper()}'"
    return None
# ---- approval policy -----------------------------------------------------------
AUTO_APPROVE_LIMIT_USD = 1_000     # small goodwill credits: no human needed
HUMAN_APPROVE_LIMIT_USD = 5_000    # above this, a VP must sign off (out of band)


def _args(function_call) -> dict:
    raw = function_call.arguments
    return json.loads(raw) if isinstance(raw, str) else dict(raw or {})


def small_credit_rule(function_call) -> bool:
    """auto_approval_rules callback: approve credits up to AUTO_APPROVE_LIMIT_USD."""
    return function_call.name == "issue_credit" and \
        float(_args(function_call).get("amount_usd", 1e12)) <= AUTO_APPROVE_LIMIT_USD


def finance_manager_policy(name: str, args: dict) -> tuple[bool, str]:
    """Stand-in for a human approver (Slack/Teams/ticket in production)."""
    amount = float(args.get("amount_usd", 0))
    if name == "issue_credit" and amount <= HUMAN_APPROVE_LIMIT_USD:
        return True, "finance manager approved"
    return False, f"over ${HUMAN_APPROVE_LIMIT_USD:,} - needs VP sign-off, rejected for now"
# ---- function middleware: runs around every tool invocation -------------------
def _audit(event: dict) -> None:
    AUDIT_LOG.parent.mkdir(exist_ok=True)
    with AUDIT_LOG.open("a") as f:
        f.write(json.dumps(event, default=str) + "\n")


def _text(result) -> str:
    if isinstance(result, list):
        return " ".join(getattr(c, "text", None) or str(c) for c in result)
    return str(result)


@function_middleware
async def sql_guard(context: FunctionInvocationContext, call_next: Callable[[], Awaitable[None]]) -> None:
    """Policy enforcement: block anything that is not a single read-only query."""
    if context.function.name == "run_sql":
        reason = check_sql(str(dict(context.arguments).get("query", "")))
        if reason:
            context.result = f"BLOCKED by data-access policy: {reason}. The database is read-only for you."
            context.metadata["blocked"] = reason
            return  # do not call_next(): the tool never runs
    await call_next()


@function_middleware
async def audit_trail(context: FunctionInvocationContext, call_next: Callable[[], Awaitable[None]]) -> None:
    """Observability: append one JSON line per tool call (who, what, how long, outcome)."""
    started = time.perf_counter()
    status, error = "ok", None
    try:
        await call_next()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        out = error or _text(context.result)
        if error:
            status = "error"
        elif context.metadata.get("blocked"):
            status = "blocked"
        elif out.startswith(("REJECTED", "ERROR", "SQL ERROR")):
            status = "rejected" if out.startswith("REJECTED") else "error"
        _audit({"ts": time.time(), "tool": context.function.name, "args": dict(context.arguments),
                "status": status, "ms": round((time.perf_counter() - started) * 1000, 1),
                "result": out[:300]})
        print(f"   [{status:8s}] {context.function.name}({_short(dict(context.arguments))})")


def _short(args: dict) -> str:
    s = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return re.sub(r"\s+", " ", s)[:110]
