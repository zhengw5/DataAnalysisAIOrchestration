"""Shared fixtures: a tiny locked-down DuckDB built from made-up CSVs."""

from __future__ import annotations

import pytest

from daio import data

ORDERS_CSV = """order_id,customer_id,order_status
o1,c1,delivered
o2,c2,delivered
o3,c3,canceled
"""

ORDER_ITEMS_CSV = """order_id,order_item_id,price
o1,1,10.0
o1,2,15.0
o2,1,20.0
"""


@pytest.fixture
def csv_dir(tmp_path):
    d = tmp_path / "csv"
    d.mkdir()
    (d / "olist_orders_dataset.csv").write_text(ORDERS_CSV)
    (d / "olist_order_items_dataset.csv").write_text(ORDER_ITEMS_CSV)
    return d


@pytest.fixture
def db_path(tmp_path, csv_dir):
    return data.build_database(tmp_path / "test.duckdb", csv_dir=csv_dir)


@pytest.fixture
def con(db_path):
    c = data.connect_readonly(db_path)
    yield c
    c.close()
