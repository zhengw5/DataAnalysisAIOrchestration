"""safe_query: the only way agent-written SQL reaches the database.

This is the first of two layers. The connection itself (see daio.data) is
read-only with external access off, so even SQL that slips past this guard
can't write or read files. The guard exists to reject bad SQL early with a
clear reason the Query agent can act on, and to cap result size and runtime.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass

import duckdb
import pandas as pd
import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError
from sqlglot.tokens import TokenType

from daio.data import get_connection

MAX_ROWS = 5000
TIMEOUT_SECONDS = 10.0

# Statement types allowed at the top level (WITH ... SELECT parses as Select).
ALLOWED_ROOTS = (exp.Select, exp.Union)

# Node types that must not appear anywhere in the tree, including inside CTEs.
FORBIDDEN_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Drop, exp.Create,
    exp.Alter, exp.Copy, exp.Attach, exp.Detach, exp.Pragma, exp.Set,
    exp.Command, exp.Install, exp.Use, exp.Export,
)

# Keyword tokens rejected wherever they appear. Tokens skip string literals
# and quoted identifiers, so LIKE '%delete%' is fine.
FORBIDDEN_TOKENS = {
    TokenType.INSERT, TokenType.UPDATE, TokenType.DELETE, TokenType.MERGE,
    TokenType.DROP, TokenType.CREATE, TokenType.ALTER, TokenType.COPY,
    TokenType.ATTACH, TokenType.DETACH, TokenType.PRAGMA, TokenType.SET,
}

# Table functions that read files or run SQL from a string.
FORBIDDEN_FUNCTION = re.compile(
    r"^(read_\w+|\w+_scan|glob|sniff_csv|query|query_table|getenv)$", re.IGNORECASE
)


class UnsafeQueryError(ValueError):
    """The SQL was rejected by the guard. The message says why."""


class QueryTimeoutError(TimeoutError):
    """The query ran longer than the allowed time and was interrupted."""


@dataclass
class QueryResult:
    df: pd.DataFrame
    truncated: bool  # True when more than max_rows rows matched
    row_count: int  # rows in df (at most max_rows)
    elapsed_s: float


def _function_name(node: exp.Func) -> str:
    return node.name if isinstance(node, exp.Anonymous) else node.sql_name()


def check_sql(sql: str) -> exp.Expression:
    """Validate SQL without running it. Returns the parsed tree or raises."""
    try:
        statements = [s for s in sqlglot.parse(sql, dialect="duckdb") if s is not None]
    except ParseError as e:
        raise UnsafeQueryError(f"Could not parse SQL: {e}") from e
    if len(statements) != 1:
        raise UnsafeQueryError(
            f"Expected exactly one statement, got {len(statements)}."
        )
    tree = statements[0]

    if not isinstance(tree, ALLOWED_ROOTS):
        raise UnsafeQueryError(
            f"Only SELECT, UNION or WITH queries are allowed, got {type(tree).__name__}."
        )

    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise UnsafeQueryError(f"{type(node).__name__} is not allowed.")
        if isinstance(node, exp.Func) and FORBIDDEN_FUNCTION.match(_function_name(node)):
            raise UnsafeQueryError(f"Function {_function_name(node)}() is not allowed.")
        if isinstance(node, exp.Table) and isinstance(node.this, exp.Identifier):
            if node.this.args.get("quoted") and re.search(r"[./\\]", node.name):
                raise UnsafeQueryError(f"Reading files ({node.name!r}) is not allowed.")

    for token in sqlglot.tokenize(sql, dialect="duckdb"):
        if token.token_type in FORBIDDEN_TOKENS:
            raise UnsafeQueryError(f"Keyword {token.text.upper()} is not allowed.")

    return tree


def safe_query(
    sql: str,
    con: duckdb.DuckDBPyConnection | None = None,
    timeout_s: float = TIMEOUT_SECONDS,
    max_rows: int = MAX_ROWS,
) -> QueryResult:
    """Check SQL, then run it with a row cap and a timeout.

    Raises:
        UnsafeQueryError: The SQL failed a guard check.
        QueryTimeoutError: The query was interrupted after timeout_s seconds.
        duckdb.Error: The SQL is safe but invalid (e.g. unknown column). The
            Query agent feeds this message back to the LLM to fix the SQL.
    """
    check_sql(sql)
    # Each query gets its own cursor: it shares the database and its locked,
    # read-only settings, but an open result elsewhere on `con` can't block it.
    cur = (con or get_connection()).cursor()

    timer = threading.Timer(timeout_s, cur.interrupt)
    start = time.perf_counter()
    timer.start()
    try:
        df = cur.sql(sql).limit(max_rows + 1).df()
    except duckdb.InterruptException as e:
        raise QueryTimeoutError(f"Query exceeded {timeout_s:g}s and was stopped.") from e
    finally:
        timer.cancel()
        cur.close()
    elapsed = time.perf_counter() - start

    truncated = len(df) > max_rows
    if truncated:
        df = df.iloc[:max_rows]
    return QueryResult(df=df, truncated=truncated, row_count=len(df), elapsed_s=elapsed)
