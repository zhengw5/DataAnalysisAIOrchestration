"""Checks against the real Olist database. Skipped until it has been built."""

from __future__ import annotations

import pytest

from daio import config, data
from daio.schema import build_catalog
from daio.sql_guard import safe_query

pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not config.DB_PATH.exists(), reason="olist.duckdb not built"),
]

EXPECTED_ROWS = {
    "customers": 99441,
    "geolocation": 1000163,
    "order_items": 112650,
    "order_payments": 103886,
    "order_reviews": 99224,
    "orders": 99441,
    "products": 32951,
    "sellers": 3095,
    "category_translation": 71,
}


@pytest.fixture(scope="module")
def con():
    c = data.connect_readonly(config.DB_PATH)
    yield c
    c.close()


@pytest.fixture(scope="module")
def catalog(con):
    return build_catalog(con)


def test_row_counts(catalog):
    assert {name: t.row_count for name, t in catalog.items()} == EXPECTED_ROWS


def test_trap_customer_id_is_per_order(con, catalog):
    assert "customer_id" in catalog["customers"].unique_ids
    assert "customer_unique_id" not in catalog["customers"].unique_ids
    people = safe_query(
        "SELECT count(DISTINCT customer_unique_id) AS n FROM customers", con=con
    ).df["n"][0]
    assert people < EXPECTED_ROWS["customers"]


def test_trap_geolocation_join_multiplies_rows(con):
    n = safe_query(
        "SELECT count(*) AS n FROM customers c JOIN geolocation g "
        "ON c.customer_zip_code_prefix = g.geolocation_zip_code_prefix",
        con=con,
    ).df["n"][0]
    assert n > EXPECTED_ROWS["customers"] * 10


def test_trap_order_items_repeats_order_id(catalog):
    assert "order_id" in catalog["orders"].unique_ids
    assert "order_id" not in catalog["order_items"].unique_ids
