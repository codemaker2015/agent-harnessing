"""Tools the RevOps agent can call. The model never touches the database directly."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from pydantic import Field

from agent_framework import tool

HANDSON = Path(__file__).resolve().parent.parent
DB_PATH = HANDSON / "data" / "sales.db"
OUTPUT = HANDSON / "output"
REQUIRED_SECTIONS = ["## Summary", "## Root cause", "## Customer impact", "## Actions taken", "## Recommendations"]
MAX_ROWS = 200


def _readonly_connection() -> sqlite3.Connection:
    # Defence in depth: even if the SQL guard were bypassed, the connection itself is read-only.
    return sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
@tool(approval_mode="never_require")
def describe_schema() -> str:
    """List every table in the sales database with its columns and row count."""
    con = _readonly_connection()
    lines = []
    for (table,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
        cols = ", ".join(f"{c[1]} {c[2]}" for c in con.execute(f"PRAGMA table_info({table})"))
        count = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        lines.append(f"{table} ({count} rows): {cols}")
    con.close()
    return "\n".join(lines)


@tool(approval_mode="never_require")
def run_sql(query: Annotated[str, Field(description="A single read-only SQLite SELECT statement")]) -> str:
    """Run a read-only SQL query against the sales database and return rows as JSON."""
    con = _readonly_connection()
    try:
        cur = con.execute(query)
        cols = [d[0] for d in cur.description or []]
        rows = cur.fetchmany(MAX_ROWS + 1)
    except sqlite3.Error as exc:
        # Errors are observations, not crashes: give the model something it can act on.
        return f"SQL ERROR: {exc}. Check table/column names with describe_schema and retry."
    finally:
        con.close()
    truncated = len(rows) > MAX_ROWS
    payload = {"columns": cols, "rows": rows[:MAX_ROWS], "row_count": min(len(rows), MAX_ROWS),
               "truncated": truncated}
    return json.dumps(payload, default=str)
@tool(approval_mode="always_require")  # money moves -> the harness pauses for approval
def issue_credit(
    customer_id: Annotated[int, Field(description="customer_id from the customers table")],
    amount_usd: Annotated[float, Field(description="Credit amount in USD, rounded to cents")],
    reason: Annotated[str, Field(description="One-line business justification")],
) -> str:
    """Issue a goodwill credit to a customer account. Requires approval."""
    con = sqlite3.connect(DB_PATH)
    name = con.execute("SELECT name FROM customers WHERE customer_id = ?", (customer_id,)).fetchone()
    if not name:
        con.close()
        return f"ERROR: no customer with id {customer_id}"
    con.execute("INSERT INTO credits (customer_id, amount_usd, reason, approved_by, issued_at) VALUES (?,?,?,?,?)",
                (customer_id, round(amount_usd, 2), reason, "approval-workflow",
                 datetime.now(timezone.utc).isoformat(timespec="seconds")))
    con.commit()
    con.close()
    return f"Credit of ${amount_usd:,.2f} issued to {name[0]} (customer {customer_id})."
def verify_report(markdown: str) -> list[str]:
    """Deterministic checks a report must pass. Returns a list of problems (empty = OK)."""
    problems = [f"missing section '{s}'" for s in REQUIRED_SECTIONS if s.lower() not in markdown.lower()]
    con = sqlite3.connect(DB_PATH)
    issued = con.execute("""SELECT c.name, cr.amount_usd FROM credits cr
                            JOIN customers c USING (customer_id)""").fetchall()
    names = [n for (n,) in con.execute("SELECT name FROM customers")]
    con.close()
    flat = markdown.replace(",", "")
    for name, amount in issued:  # every credit really issued must be reported, with its amount
        if name not in markdown:
            problems.append(f"credit issued to {name} is not mentioned")
        elif str(int(amount)) not in flat:
            problems.append(f"amount of the credit issued to {name} (${amount:,.2f}) is missing")
    issued_names = {n for n, _ in issued}
    for name in names:  # no claiming credits that were never issued (e.g. rejected ones)
        for line in markdown.splitlines():
            if name in line and name not in issued_names and re.search(r"credit[^.]*\bissued\b", line, re.I) \
                    and not re.search(r"not|reject|declin|pending|escalat|await|requires", line, re.I):
                problems.append(f"report claims a credit was issued to {name}, but none was")
    return problems


@tool(approval_mode="never_require")
def save_report(
    filename: Annotated[str, Field(description="File name ending in .md, e.g. q3_apac_brief.md")],
    markdown: Annotated[str, Field(description="The full executive brief in Markdown")],
) -> str:
    """Validate and save the executive brief. Returns REJECTED with reasons if it fails validation."""
    problems = verify_report(markdown)
    if problems:
        return "REJECTED - fix these and call save_report again:\n- " + "\n- ".join(problems)
    OUTPUT.mkdir(exist_ok=True)
    path = OUTPUT / Path(filename).name
    path.write_text(markdown)
    return f"SAVED to {path.relative_to(HANDSON.parent)} ({len(markdown)} chars)"


ALL_TOOLS = [describe_schema, run_sql, issue_credit, save_report]
