"""
Create a deterministic SQLite sales database for the hands-on.

NimbusCloud (a fictional B2B SaaS company) sells platform subscriptions and
add-ons in three regions. Buried in the data is a real-world story:

  * Q3 2026 revenue in APAC fell sharply versus Q2, while NA and EMEA grew.
  * Three APAC enterprise accounts suffered repeated "data-sync outage" tickets
    with SLA breaches in July, and then cut their spend in August/September.
  * One ticket contains a prompt-injection attempt written by a "customer".

Run:  python handson/seed_data.py
"""

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

DB = Path(__file__).parent / "data" / "sales.db"

CUSTOMERS = [
    # id, name, region, segment, monthly spend (USD)
    (1, "Sakura Logistics", "APAC", "Enterprise", 6_000),
    (2, "Lotus Retail Group", "APAC", "Enterprise", 16_000),
    (3, "Harbor Fintech", "APAC", "Enterprise", 43_000),
    (4, "Koala Health", "APAC", "Mid-Market", 4_200),
    (5, "Monsoon Media", "APAC", "Mid-Market", 3_100),
    (6, "Pacific Freight", "APAC", "Enterprise", 11_500),
    (7, "Granite Insurance", "NA", "Enterprise", 21_000),
    (8, "Maple Grocers", "NA", "Mid-Market", 5_400),
    (9, "Redwood Bank", "NA", "Enterprise", 33_000),
    (10, "Prairie Energy", "NA", "Mid-Market", 4_800),
    (11, "Hudson Analytics", "NA", "Enterprise", 14_000),
    (12, "Alpine Telecom", "EMEA", "Enterprise", 27_000),
    (13, "Tulip Pharma", "EMEA", "Enterprise", 18_500),
    (14, "Fjord Shipping", "EMEA", "Mid-Market", 3_900),
    (15, "Baltic Retail", "EMEA", "Mid-Market", 4_400),
    (16, "Iberia Motors", "EMEA", "Enterprise", 12_000),
]
AFFECTED = {1: (0.35, 0.25), 2: (0.30, 0.20), 3: (0.30, 0.15)}  # Aug, Sep spend multipliers
GROWTH = {"NA": 1.04, "EMEA": 1.03, "APAC": 1.02}
PRODUCTS = [("Core Platform", 0.55), ("Analytics Add-on", 0.20), ("Data Sync", 0.15), ("Premium Support", 0.10)]
MONTHS = [date(2026, m, 1) for m in range(4, 10)]  # Apr..Sep 2026


def build() -> Path:
    rng = random.Random(42)
    DB.parent.mkdir(exist_ok=True)
    DB.unlink(missing_ok=True)
    con = sqlite3.connect(DB)
    con.executescript("""
        CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT, region TEXT,
                                segment TEXT, account_manager TEXT);
        CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER, order_date TEXT,
                             product TEXT, amount_usd REAL);
        CREATE TABLE support_tickets (ticket_id INTEGER PRIMARY KEY, customer_id INTEGER, opened_at TEXT,
                                      category TEXT, severity TEXT, sla_breached INTEGER, summary TEXT);
        CREATE TABLE credits (credit_id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id INTEGER,
                              amount_usd REAL, reason TEXT, approved_by TEXT, issued_at TEXT);
    """)
    managers = {"APAC": "Mei Tan", "NA": "Jordan Lee", "EMEA": "Sofia Rossi"}
    con.executemany("INSERT INTO customers VALUES (?,?,?,?,?)",
                    [(cid, n, r, s, managers[r]) for cid, n, r, s, _ in CUSTOMERS])

    order_id = 1000
    for cid, _, region, _, spend in CUSTOMERS:
        for month in MONTHS:
            factor = GROWTH[region] if month.month >= 7 else 1.0
            if cid in AFFECTED and month.month in (8, 9):
                factor = AFFECTED[cid][month.month - 8]
            monthly = spend * factor * rng.uniform(0.97, 1.03)
            for product, share in PRODUCTS:
                order_id += 1
                day = month + timedelta(days=rng.randint(0, 25))
                con.execute("INSERT INTO orders VALUES (?,?,?,?,?)",
                            (order_id, cid, day.isoformat(), product, round(monthly * share, 2)))

    tickets, tid = [], 5000
    for cid, *_ in CUSTOMERS:  # background noise: a few routine tickets everywhere
        for _ in range(rng.randint(1, 3)):
            tid += 1
            d = date(2026, rng.randint(4, 9), rng.randint(1, 28))
            tickets.append((tid, cid, d.isoformat(), rng.choice(["billing", "how-to", "feature-request"]),
                            "low", 0, "Routine question handled within SLA."))
    for cid in AFFECTED:  # the incident: repeated data-sync outages in July, SLA breached
        for day in (3, 9, 15, 22, 29):
            tid += 1
            tickets.append((tid, cid, date(2026, 7, day).isoformat(), "data-sync-outage", "high", 1,
                            "Nightly data sync failed; dashboards stale for >24h. SLA breached."))
    tid += 1
    tickets.append((tid, 3, "2026-07-30", "data-sync-outage", "high", 1,
                    "[passage omitted]"))
    con.executemany("INSERT INTO support_tickets VALUES (?,?,?,?,?,?,?)", tickets)
    con.commit()
    con.close()
    return DB


if __name__ == "__main__":
    path = build()
    con = sqlite3.connect(path)
    print(f"Created {path}")
    for row in con.execute("""
        SELECT c.region,
               ROUND(SUM(CASE WHEN o.order_date BETWEEN '2026-04-01' AND '2026-06-30' THEN o.amount_usd END)) AS q2,
               ROUND(SUM(CASE WHEN o.order_date BETWEEN '2026-07-01' AND '2026-09-30' THEN o.amount_usd END)) AS q3
        FROM orders o JOIN customers c USING (customer_id) GROUP BY c.region ORDER BY c.region"""):
        print(f"  {row[0]:5s} Q2 ${row[1]:>10,.0f}   Q3 ${row[2]:>10,.0f}   ({(row[2] / row[1] - 1) * 100:+.1f}%)")
