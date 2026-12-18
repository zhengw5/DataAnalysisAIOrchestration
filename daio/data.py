"""Building and opening the Olist DuckDB database.

The database is built once with a writable connection, then always opened
read-only with external access disabled and the configuration locked:

- read_only=True stops writes, but SQL could still read arbitrary files,
  e.g. SELECT * FROM read_csv('/some/file').
- enable_external_access=False closes that hole (files, URLs, ATTACH).
- lock_configuration=true stops a query from turning either setting back on.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from daio import config

KAGGLE_DATASET = "olistbr/brazilian-ecommerce"

# CSV file stem -> table name. Anything not listed gets its prefix/suffix stripped.
TABLE_NAMES = {
    "product_category_name_translation": "category_translation",
}

_connection: duckdb.DuckDBPyConnection | None = None


def table_name_for(csv_path: Path) -> str:
    """Shorten an Olist CSV name: olist_orders_dataset.csv -> orders."""
    stem = csv_path.stem
    if stem in TABLE_NAMES:
        return TABLE_NAMES[stem]
    return stem.removeprefix("olist_").removesuffix("_dataset")


def download_dataset() -> Path:
    """Download the Olist CSVs with kagglehub (cached after the first run)."""
    import kagglehub

    return Path(kagglehub.dataset_download(KAGGLE_DATASET))


def build_database(
    path: Path | str = config.DB_PATH,
    csv_dir: Path | str | None = None,
    force: bool = False,
) -> Path:
    """Create the DuckDB file with one table per CSV. Skips if it already exists.

    Args:
        path: Where to write the database.
        csv_dir: Folder of CSVs; downloads the Kaggle dataset when omitted.
        force: Rebuild even if the file exists.
    """
    path = Path(path)
    if path.exists() and not force:
        return path
    if path.exists():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    csv_dir = Path(csv_dir) if csv_dir else download_dataset()

    con = duckdb.connect(str(path))
    try:
        for csv in sorted(csv_dir.glob("*.csv")):
            table = table_name_for(csv)
            try:
                con.execute(
                    f'CREATE TABLE "{table}" AS SELECT * FROM read_csv_auto(?)',
                    [str(csv)],
                )
            except duckdb.Error:
                # Fallback for files DuckDB's sniffer can't handle, e.g. text
                # fields spanning multiple lines in the reviews file.
                import pandas as pd

                df = pd.read_csv(csv)  # noqa: F841 (referenced by DuckDB below)
                con.execute(f'CREATE TABLE "{table}" AS SELECT * FROM df')
    finally:
        con.close()
    return path


def connect_readonly(path: Path | str = config.DB_PATH) -> duckdb.DuckDBPyConnection:
    """Open the database read-only, without external access, config locked."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run build_database() first.")
    con = duckdb.connect(
        str(path), read_only=True, config={"enable_external_access": False}
    )
    con.execute("SET lock_configuration = true")
    return con


def get_connection() -> duckdb.DuckDBPyConnection:
    """Return the shared locked-down connection, opening it on first use."""
    global _connection
    if _connection is None:
        _connection = connect_readonly(config.DB_PATH)
    return _connection
