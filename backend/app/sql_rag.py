"""SQL RAG over mediassist.db as a plain Python function with three explicit steps:

    1. generate_sql  – LLM translates the natural-language question into SQLite SQL
    2. clean_sql     – strip markdown fences / prose so only one SELECT statement remains
    3. execute_sql + answer – run it read-only, then let the LLM phrase the result

Safety: the DB is opened read-only (`mode=ro`), only a single SELECT/WITH statement is
allowed, and rows returned to the LLM are capped.
"""
from __future__ import annotations

import logging
import re
import sqlite3
from functools import lru_cache

from .config import DB_PATH
from .llm import chat

log = logging.getLogger("medibot.sql")

MAX_ROWS_TO_LLM = 50

_FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex)\b", re.I)


def _connect() -> sqlite3.Connection:
    return sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)


@lru_cache(maxsize=1)
def schema_description() -> str:
    """Introspect the schema + representative values so the LLM writes grounded SQL."""
    con = _connect()
    try:
        parts = []
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        for t in tables:
            ddl = con.execute("SELECT sql FROM sqlite_master WHERE name=?", (t,)).fetchone()[0]
            parts.append(ddl.strip() + ";")
            cols = [r[1] for r in con.execute(f"PRAGMA table_info({t})")]
            for c in cols:
                n_distinct = con.execute(f"SELECT COUNT(DISTINCT {c}) FROM {t}").fetchone()[0]
                if n_distinct <= 12:
                    vals = [r[0] for r in con.execute(f"SELECT DISTINCT {c} FROM {t} WHERE {c} IS NOT NULL")]
                    parts.append(f"-- {t}.{c} values: {vals}")
            date_cols = [c for c in cols if c.endswith("_date")]
            for c in date_cols:
                lo, hi = con.execute(f"SELECT MIN({c}), MAX({c}) FROM {t}").fetchone()
                parts.append(f"-- {t}.{c} range: {lo} .. {hi} (ISO 'YYYY-MM-DD' text, NULL if not yet set)")
            sample = con.execute(f"SELECT * FROM {t} LIMIT 2").fetchall()
            parts.append(f"-- {t} sample rows: {sample}")
        return "\n".join(parts)
    finally:
        con.close()


@lru_cache(maxsize=1)
def reference_date() -> str:
    """The dataset is historical (2024), so 'today' is anchored to the latest date in the data."""
    con = _connect()
    try:
        row = con.execute(
            "SELECT MAX(d) FROM (SELECT MAX(submitted_date) d FROM claims UNION ALL "
            "SELECT MAX(resolved_date) FROM claims UNION ALL SELECT MAX(raised_date) FROM maintenance_tickets "
            "UNION ALL SELECT MAX(resolved_date) FROM maintenance_tickets)"
        ).fetchone()
        return row[0]
    finally:
        con.close()


SQL_SYSTEM_PROMPT = """You are an expert SQLite analyst for MediAssist Health Network.
Write ONE SQLite SELECT query that answers the user's question using only this schema:

{schema}

Rules:
- Treat {ref_date} as "today" for relative dates ("last month" = the calendar month before {ref_date}'s month,
  "this year" = the year of {ref_date}). Dates are ISO text; use strftime/date() functions.
- Use only the tables and columns above; use exact categorical values shown (lower-case, underscores).
- For text matches on names use LIKE with wildcards, case-insensitive.
- Money columns are in Indian Rupees (INR). Round averages to 2 decimals.
- Return a read-only SELECT (CTEs allowed). Never modify data.
- Output ONLY the SQL statement, no explanation."""


def generate_sql(question: str) -> str:
    """Step 1: natural language -> raw LLM output containing SQL."""
    system = SQL_SYSTEM_PROMPT.format(schema=schema_description(), ref_date=reference_date())
    return chat(system, question, max_tokens=512)


def clean_sql(raw: str) -> str:
    """Step 2: extract exactly one SELECT/WITH statement from raw LLM output."""
    text = raw.strip()
    fence = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, re.S | re.I)
    if fence:
        text = fence.group(1).strip()
    start = re.search(r"\b(WITH|SELECT)\b", text, re.I)
    if not start:
        raise ValueError(f"No SELECT statement found in LLM output: {raw[:200]!r}")
    text = text[start.start():]
    stmt = text.split(";")[0].strip()  # first statement only
    if _FORBIDDEN.search(stmt):
        raise ValueError("Refusing to run a non read-only SQL statement")
    return stmt


def execute_sql(sql: str) -> tuple[list[str], list[tuple]]:
    """Step 3a: run against the read-only DB."""
    con = _connect()
    try:
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description or []]
        return cols, cur.fetchall()
    finally:
        con.close()


ANSWER_SYSTEM_PROMPT = """You are MediBot, the MediAssist analytics assistant. Answer the user's question in clear,
concise natural language using ONLY the SQL result provided. State numbers exactly as given
(format money as INR with thousands separators). If the result is empty, say no matching records were found.
Do not invent data. Mention the time window assumed if the question used relative dates."""


def answer_from_result(question: str, sql: str, cols: list[str], rows: list[tuple]) -> str:
    """Step 3b: SQL result -> natural-language answer."""
    shown = rows[:MAX_ROWS_TO_LLM]
    table = "\n".join([" | ".join(cols)] + [" | ".join("NULL" if v is None else str(v) for v in r) for r in shown])
    note = f"\n(showing {len(shown)} of {len(rows)} rows)" if len(rows) > len(shown) else ""
    user = (f"Question: {question}\nReference 'today': {reference_date()}\n"
            f"SQL executed:\n{sql}\n\nResult ({len(rows)} rows):\n{table}{note}")
    return chat(ANSWER_SYSTEM_PROMPT, user, max_tokens=600)


def sql_rag_chain_detailed(question: str, max_attempts: int = 2) -> dict:
    """Same chain as `sql_rag_chain`, but also returns the SQL and raw rows (for the API/README)."""
    error = None
    for attempt in range(1, max_attempts + 1):
        prompt = question if error is None else (
            f"{question}\n\nThe previous query failed with: {error}\nFix it and return only the corrected SQL.")
        raw = generate_sql(prompt)
        try:
            sql = clean_sql(raw)
            cols, rows = execute_sql(sql)
        except (ValueError, sqlite3.Error) as exc:
            error = str(exc)
            log.warning("SQL attempt %d failed: %s | raw=%r", attempt, error, raw[:300])
            continue
        log.info("SQL: %s -> %d rows", sql, len(rows))
        return {"answer": answer_from_result(question, sql, cols, rows), "sql": sql, "columns": cols,
                "rows": rows[:MAX_ROWS_TO_LLM], "row_count": len(rows)}
    return {"answer": f"I couldn't build a valid query for that question ({error}). Please rephrase.",
            "sql": None, "columns": [], "rows": [], "row_count": 0}


def sql_rag_chain(question: str) -> str:
    """Plain-Python SQL RAG chain: NL -> SQL (LLM) -> clean -> execute -> NL answer (LLM)."""
    return sql_rag_chain_detailed(question)["answer"]
