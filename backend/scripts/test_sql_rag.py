"""Run sql_rag_chain against analytical questions and cross-check with hand-written SQL.

    cd backend && .venv/bin/python -m scripts.test_sql_rag   (needs GROQ_API_KEY)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.sql_rag import execute_sql, reference_date, sql_rag_chain_detailed  # noqa: E402

# (question, ground-truth SQL written by hand)
QUESTIONS: list[tuple[str, str]] = [
    ("How many billing claims were escalated last month?",
     "SELECT COUNT(*) FROM claims WHERE status='escalated' AND strftime('%Y-%m', submitted_date)='2024-11'"),
    ("What is the total approved amount per insurer?",
     "SELECT insurer, SUM(approved_amount) FROM claims GROUP BY insurer ORDER BY 2 DESC"),
    ("Which department has the highest average claimed amount?",
     "SELECT department, ROUND(AVG(claimed_amount),2) a FROM claims GROUP BY department ORDER BY a DESC LIMIT 1"),
    ("How many maintenance tickets are still open or in progress at each campus?",
     "SELECT campus, COUNT(*) FROM maintenance_tickets WHERE status IN ('open','in_progress') GROUP BY campus"),
    ("What is the claim rejection rate for each claim type?",
     "SELECT claim_type, ROUND(100.0*SUM(status='rejected')/COUNT(*),2) FROM claims GROUP BY claim_type"),
    ("Which equipment has the most escalated maintenance tickets?",
     "SELECT equipment_name, COUNT(*) c FROM maintenance_tickets WHERE status='escalated' "
     "GROUP BY equipment_name ORDER BY c DESC"),
    ("What is the average resolution time in days for resolved maintenance tickets by category?",
     "SELECT category, ROUND(AVG(julianday(resolved_date)-julianday(raised_date)),2) FROM maintenance_tickets "
     "WHERE status='resolved' GROUP BY category"),
]


def main() -> None:
    print(f"Reference 'today' = {reference_date()}\n")
    for q, truth_sql in QUESTIONS:
        res = sql_rag_chain_detailed(q)
        _, truth = execute_sql(truth_sql)
        print("Q:", q)
        print("  generated SQL:", res["sql"])
        print("  rows:", res["rows"][:8])
        print("  ground truth :", truth[:8])
        print("  answer:", res["answer"].replace("\n", " ")[:400])
        print()


if __name__ == "__main__":
    from app.vectorstore import close_client
    try:
        main()
    finally:
        close_client()
