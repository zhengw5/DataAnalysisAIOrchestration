"""Schema catalog: what the agents know about the database.

The catalog records each table's columns, row count, grain (which *_id
columns are unique) and the actual values of low-cardinality text columns.
`render_schema_text` turns it into SCHEMA_TEXT for the Query agent's prompt.

KNOWN_TRAPS is kept separate on purpose: only the Critic gets it, so the
eval set (step 9) can measure whether the Critic catches these mistakes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import duckdb

MAX_LISTED_VALUES = 20

KNOWN_TRAPS = [
    "customers.customer_id is a new ID on every order; customer_unique_id is the "
    "actual person. Counting customers with customer_id overcounts repeat buyers.",
    "geolocation has many rows per zip code prefix. Joining on zip code multiplies "
    "rows; aggregate geolocation to one row per zip first.",
    "order_items has one row per item, not per order. Summing order_payments after "
    "joining to order_items double-counts payments on multi-item orders.",
]


@dataclass
class ColumnInfo:
    name: str
    type: str
    is_unique: bool | None = None  # set for *_id columns
    null_count: int | None = None  # set for *_id columns
    values: list[str] | None = None  # set for low-cardinality text columns


@dataclass
class TableInfo:
    name: str
    row_count: int
    columns: list[ColumnInfo] = field(default_factory=list)

    @property
    def unique_ids(self) -> list[str]:
        return [c.name for c in self.columns if c.is_unique]


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _one_row(con: duckdb.DuckDBPyConnection, sql: str) -> tuple:
    # fetchall(), not fetchone(): in DuckDB 2.x fetchone() leaves the result
    # open, which blocks the next query on the same connection.
    return con.execute(sql).fetchall()[0]


def build_catalog(con: duckdb.DuckDBPyConnection) -> dict[str, TableInfo]:
    """Inspect every table in the database. Read-only."""
    catalog: dict[str, TableInfo] = {}
    tables = [r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = 'main' ORDER BY table_name"
    ).fetchall()]

    for table in tables:
        t = _quote(table)
        row_count = _one_row(con, f"SELECT count(*) FROM {t}")[0]
        info = TableInfo(name=table, row_count=row_count)
        cols = con.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = 'main' AND table_name = ? ORDER BY ordinal_position",
            [table],
        ).fetchall()

        for name, dtype in cols:
            col = ColumnInfo(name=name, type=dtype)
            c = _quote(name)
            if name.endswith("_id"):
                distinct, nulls = _one_row(
                    con, f"SELECT count(DISTINCT {c}), count(*) - count({c}) FROM {t}"
                )
                col.is_unique = nulls == 0 and distinct == row_count
                col.null_count = nulls
            elif dtype == "VARCHAR":
                distinct = _one_row(con, f"SELECT count(DISTINCT {c}) FROM {t}")[0]
                if 0 < distinct <= MAX_LISTED_VALUES:
                    col.values = [r[0] for r in con.execute(
                        f"SELECT DISTINCT {c} FROM {t} WHERE {c} IS NOT NULL ORDER BY 1"
                    ).fetchall()]
            info.columns.append(col)
        catalog[table] = info
    return catalog


def render_schema_text(catalog: dict[str, TableInfo]) -> str:
    """Compact text description of the catalog, for LLM prompts."""
    blocks = []
    for table in catalog.values():
        grain = ", ".join(table.unique_ids) or "no single unique *_id column"
        lines = [f"TABLE {table.name} ({table.row_count:,} rows; unique: {grain})"]
        for col in table.columns:
            line = f"  {col.name} {col.type}"
            if col.is_unique is False:
                line += " [not unique]"
            if col.null_count:
                line += f" [{col.null_count:,} nulls]"
            if col.values:
                line += " values: " + ", ".join(col.values)
            lines.append(line)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
