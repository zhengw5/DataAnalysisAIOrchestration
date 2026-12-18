"""Tests for the two safety layers: safe_query, and the locked-down connection."""

from __future__ import annotations

import duckdb
import pytest

from daio import data
from daio.schema import build_catalog, render_schema_text
from daio.sql_guard import QueryTimeoutError, UnsafeQueryError, safe_query

# --- Layer 1: safe_query rejects unsafe SQL -------------------------------

REJECTED = {
    "delete": "DELETE FROM orders",
    "drop": "DROP TABLE orders",
    "two statements": "SELECT 1; SELECT 2",
    "read_csv": "SELECT * FROM read_csv('/etc/passwd')",
    "read_csv_auto": "SELECT * FROM read_csv_auto('x.csv')",
    "file as table": "SELECT * FROM 'secrets.csv'",
    "parquet_scan": "SELECT * FROM parquet_scan('x.parquet')",
    "glob": "SELECT * FROM glob('*')",
    "query()": "SELECT * FROM query('DROP TABLE orders')",
    "insert": "INSERT INTO orders VALUES ('o9', 'c9', 'x')",
    "update": "UPDATE orders SET order_status = 'x'",
    "create": "CREATE TABLE x AS SELECT 1",
    "alter": "ALTER TABLE orders ADD COLUMN x INT",
    "copy": "COPY orders TO 'out.csv'",
    "attach": "ATTACH 'other.duckdb'",
    "pragma": "PRAGMA table_info('orders')",
    "set": "SET enable_external_access = true",
    "install": "INSTALL httpfs",
    "load": "LOAD httpfs",
    "delete in cte": "WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d",
    "describe": "DESCRIBE orders",
}


@pytest.mark.parametrize("sql", REJECTED.values(), ids=REJECTED.keys())
def test_guard_rejects(con, sql):
    with pytest.raises(UnsafeQueryError):
        safe_query(sql, con=con)


ALLOWED = {
    "select": "SELECT * FROM orders",
    "cte": "WITH d AS (SELECT * FROM orders) SELECT count(*) AS n FROM d",
    "union": "SELECT order_id FROM orders UNION SELECT order_id FROM order_items",
    "keyword in string": "SELECT * FROM orders WHERE order_status LIKE '%delete%'",
    "join": "SELECT o.order_id, sum(i.price) AS total FROM orders o "
            "JOIN order_items i USING (order_id) GROUP BY 1",
}


@pytest.mark.parametrize("sql", ALLOWED.values(), ids=ALLOWED.keys())
def test_guard_allows(con, sql):
    result = safe_query(sql, con=con)
    assert result.row_count == len(result.df)
    assert result.truncated is False
    assert result.elapsed_s >= 0


def test_result_is_capped_and_flagged(con):
    result = safe_query("SELECT * FROM range(20)", con=con, max_rows=5)
    assert result.truncated is True
    assert result.row_count == 5


def test_exact_cap_is_not_truncated(con):
    result = safe_query("SELECT * FROM range(5)", con=con, max_rows=5)
    assert result.truncated is False
    assert result.row_count == 5


def test_slow_query_times_out(con):
    slow = "SELECT count(*) FROM range(100000000) a, range(100000000) b"
    with pytest.raises(QueryTimeoutError):
        safe_query(slow, con=con, timeout_s=0.3)
    # The connection still works afterwards.
    assert safe_query("SELECT 1 AS x", con=con).row_count == 1


def test_invalid_but_safe_sql_raises_duckdb_error(con):
    with pytest.raises(duckdb.Error, match="no_such_column"):
        safe_query("SELECT no_such_column FROM orders", con=con)


# --- Layer 2: the connection blocks these even without the guard ----------


def test_direct_write_fails(con):
    with pytest.raises(duckdb.Error):
        con.execute("DELETE FROM orders")


def test_direct_file_read_fails(con, csv_dir):
    path = str(csv_dir / "olist_orders_dataset.csv")
    with pytest.raises(duckdb.Error):
        con.execute(f"SELECT * FROM read_csv('{path}')")


def test_external_access_cannot_be_reenabled(con):
    with pytest.raises(duckdb.Error):
        con.execute("SET enable_external_access = true")
    with pytest.raises(duckdb.Error):
        con.execute("SET lock_configuration = false")


def test_connect_readonly_requires_built_db(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.connect_readonly(tmp_path / "missing.duckdb")


# --- Database build and schema catalog ------------------------------------


def test_build_uses_short_table_names(con):
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    assert tables == {"orders", "order_items"}


def test_build_skips_existing_file(db_path, csv_dir):
    mtime = db_path.stat().st_mtime_ns
    data.build_database(db_path, csv_dir=csv_dir)
    assert db_path.stat().st_mtime_ns == mtime


def test_catalog_detects_grain_and_values(con):
    catalog = build_catalog(con)
    orders, items = catalog["orders"], catalog["order_items"]
    assert orders.row_count == 3
    assert orders.unique_ids == ["order_id", "customer_id"]
    assert items.unique_ids == []  # order_id repeats: one row per item
    status = next(c for c in orders.columns if c.name == "order_status")
    assert status.values == ["canceled", "delivered"]


def test_safe_query_works_after_building_catalog(con):
    # Regression: build_catalog once left a DuckDB result open (fetchone),
    # which made the next query on the shared connection fail.
    build_catalog(con)
    assert safe_query("SELECT count(*) AS n FROM orders", con=con).df["n"][0] == 3


def test_safe_query_unaffected_by_open_result(con):
    con.execute("SELECT * FROM range(10)").fetchone()  # leaves a result open
    assert safe_query("SELECT 1 AS x", con=con).row_count == 1


def test_schema_text_mentions_grain(con):
    text = render_schema_text(build_catalog(con))
    assert "TABLE order_items (3 rows; unique: no single unique *_id column)" in text
    assert "order_id VARCHAR [not unique]" in text
    assert "values: canceled, delivered" in text
