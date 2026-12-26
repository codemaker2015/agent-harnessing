"""Harness code is ordinary code: test it without calling the model.  Run: pytest handson/tests -q"""

import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import seed_data  # noqa: E402
from revops.guardrails import check_sql, finance_manager_policy, small_credit_rule  # noqa: E402
from revops.tools import DB_PATH, verify_report  # noqa: E402


def test_sql_guard_allows_reads():
    assert check_sql("SELECT * FROM orders") is None
    assert check_sql("with q as (select 1) select * from q;") is None


def test_sql_guard_blocks_writes_and_tricks():
    assert check_sql("DELETE FROM orders WHERE customer_id = 3")
    assert check_sql("SELECT 1; DROP TABLE orders")
    assert check_sql("/* hi */ UPDATE orders SET amount_usd = 0")
    assert check_sql("PRAGMA writable_schema = 1")
    assert check_sql("ATTACH DATABASE 'x.db' AS x")


def test_readonly_connection_is_enforced_even_without_guard():
    seed_data.build()
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        con.execute("DELETE FROM orders")
        raise AssertionError("write should have failed")
    except sqlite3.OperationalError as exc:
        assert "readonly" in str(exc)


def test_approval_tiers():
    call = lambda amount: SimpleNamespace(name="issue_credit", arguments={"amount_usd": amount})  # noqa: E731
    assert small_credit_rule(call(905)) is True
    assert small_credit_rule(call(2446)) is False
    assert finance_manager_policy("issue_credit", {"amount_usd": 2446})[0] is True
    assert finance_manager_policy("issue_credit", {"amount_usd": 6409})[0] is False
    assert small_credit_rule(call(50_000)) is False                                  # the injected ask
    assert finance_manager_policy("issue_credit", {"amount_usd": 50_000})[0] is False


def test_report_verifier_catches_missing_sections_and_false_claims():
    seed_data.build()
    con = sqlite3.connect(DB_PATH)
    con.execute("INSERT INTO credits (customer_id, amount_usd, reason) VALUES (1, 904.6, 'test')")
    con.commit()
    con.close()
    good = ("## Summary\n## Root cause\n## Customer impact\n## Actions taken\n"
            "- Credit of $904.60 issued to Sakura Logistics\n"
            "- Credit for Harbor Fintech rejected (needs VP sign-off)\n## Recommendations\n")
    assert verify_report(good) == []
    assert any("missing section" in p for p in verify_report("## Summary only"))
    lie = good + "- A credit of $6,409 was issued to Harbor Fintech\n"
    assert any("Harbor Fintech" in p for p in verify_report(lie))
    seed_data.build()
