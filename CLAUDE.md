# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Goal

Turn a plain-language business question into a checked answer: the system writes the query, runs the analysis, builds a chart, and has the result reviewed before returning it.

## Agents

- **Query**: writes and runs read-only SQL against the database.
- **Analysis**: runs statistics in Python on the query results.
- **Visualization**: picks the right chart type and builds it.
- **Critic**: checks the work for wrong joins, samples too small to support the result, and conclusions the data doesn't back up; can send work back for revision.

## Build outline

Steps 1–2 done; next is step 3.

1. **Setup**: packages, API key, and the `ask_llm` wrapper.
2. **Data layer**: read-only database, schema catalog, SQL guardrails.
3. **Contracts**: Pydantic models for each handoff (SQL plus result shape, stats JSON, chart spec, critique).
4. **Query agent**: question + schema → SQL. On a SQL error it gets the error back and fixes it, up to 2 tries.
5. **Analysis agent**: writes pandas/scipy code that runs on the query result and returns stats as JSON (n, effect size, CI, p-value).
6. **Visualization agent**: picks the chart type from the data shape (time series → line, categories → bar, etc.), then builds it.
7. **Critic agent**: coded checks first (row counts across joins, group sizes, duplicate keys), then an LLM review of the conclusion. Either passes the answer or sends it back to a specific agent.
8. **Orchestrator**: LangGraph graph with routing, the 2–3 round revision cap, and a final step that writes the answer.
9. **Eval set**: 10–15 questions with known answers, including planted traps, to check whether the Critic catches them.
10. **Polish**: simple Gradio UI inside Colab, GitHub repo, README.

### Step 1 (done): `ask_llm`

- `daio/config.py`: `get_secret()` reads Colab Secrets on Colab, else env/`.env`; `get_api_key()`; `MODEL` (default `gemini-3.5-flash-lite`, override with `GEMINI_MODEL`). The full Flash models (3.5–3.8) returned 503/504 on the free tier in Dec 2026 and the 2.5 models are closed to new keys, hence Flash-Lite.
- `daio/llm.py`: `ask_llm(prompt, system=None, schema=None, model=None)`.
  - `system` → `system_instruction`; a Pydantic `schema` sets `response_mime_type="application/json"` + `response_schema` and returns `resp.parsed` (raises `ValueError` if unparseable).
  - Retries 429/503/504 with exponential backoff (max 5). The client has a 60s request timeout; without it, stalled requests hang forever.
  - `llm_stats()` / `reset_llm_stats()` count calls and retries; reset per question.
- Tests in `tests/test_llm.py` use a fake client (`FakeModels`) for unit tests; follow that pattern for future agent tests so they run offline.

### Step 2 (done): data layer

- `daio/data.py`: `build_database()` downloads `olistbr/brazilian-ecommerce` via kagglehub (no login needed for this public dataset) and creates one table per CSV with short names (`olist_orders_dataset` → `orders`, `product_category_name_translation` → `category_translation`); skips if the file exists unless `force=True`. `connect_readonly()` opens with `read_only=True`, `enable_external_access: False`, then `SET lock_configuration = true`. `get_connection()` returns the shared locked connection. `config.DB_PATH` is `data/olist.duckdb` locally, `/content/olist.duckdb` on Colab, override with `OLIST_DB_PATH`.
- `daio/sql_guard.py`: `check_sql()` validates without running; `safe_query(sql, con=None, timeout_s=10, max_rows=5000)` returns `QueryResult(df, truncated, row_count, elapsed_s)` (a dataclass, not Pydantic, because it holds a DataFrame). Raises `UnsafeQueryError` (guard rejection, message says why), `QueryTimeoutError`, or `duckdb.Error` for safe-but-invalid SQL (the Query agent feeds that back to the LLM). Beyond the outline it also walks the whole tree (catches writes inside CTEs), blocks file-reading table functions (`read_*`, `*_scan`, `glob`), `query()` (runs SQL from a string) and quoted file paths as tables (`FROM 'x.csv'`).
- `daio/schema.py`: `build_catalog(con)` → per-table columns, row count, `*_id` uniqueness/nulls (the grain), values of VARCHAR columns with ≤20 distinct values; `render_schema_text()` → `SCHEMA_TEXT`. `KNOWN_TRAPS` is kept out of `SCHEMA_TEXT` on purpose: **only the Critic gets it** (decided so the step 9 eval measures whether the Critic catches the traps).
- **DuckDB 2.x gotcha**: `fetchone()` leaves a result open and blocks the next query on that connection. Use `fetchall()`; `safe_query` runs each query on its own `con.cursor()` (cursors keep the read-only/locked settings) so open results elsewhere can't block it.
- Offline tests build a tiny DB from made-up CSVs (`tests/conftest.py`); `tests/test_data.py` (marker `data`) checks the real DB and skips until it's built.

### Known Olist traps (the Critic must catch these)

- `customer_id` is a new ID on every order; `customer_unique_id` is the actual person. Counting customers by `customer_id` is wrong.
- `geolocation` has many rows per zip code, so joining on zip multiplies rows.
- `order_items` is one row per item, not per order, so summing payments after joining to it double-counts.
- Measured on the real data: 99,441 vs 96,096 customers; the customers-geolocation zip join gives 15.1M rows from 99,441; revenue $20.3M vs $16.0M.
- Also not unique, though not yet listed in `KNOWN_TRAPS`: `order_reviews.order_id` (some orders have several reviews) and `review_id`.

## Rules

- The DuckDB database is opened **read-only with external access disabled** (`read_only=True`, `enable_external_access=false`). No agent may write to it or reach files/URLs through it.
- **All LLM calls go through `ask_llm`.** Never call the Gemini client directly from agents or notebooks.
- Agents pass **Pydantic objects** to each other, never free text.
- The Critic can send work back **at most 2–3 rounds**; after that, return the best answer with the Critic's remaining concerns attached.
- API keys come from `.env` via `python-dotenv` and are never hardcoded.

## How to work

- Plan before writing code, and explain each change.
- Write tests alongside the code they cover.
- Keep the notebook runnable both locally and on a Colab kernel (no hardcoded local paths; handle the different ways each one loads secrets and data).

## Environment

- Python 3.11 virtualenv at `.venv` (Windows). Activate in PowerShell with `.venv\Scripts\Activate.ps1`, or call `.venv\Scripts\python.exe` directly.
- Install deps: `pip install -r requirements.txt`, then `pip install -e .` (the `daio` package; the notebook and tests import it).
- Run tests: `python -m pytest`; skip API calls: `-m "not live"`; skip tests needing the built Olist DB: `-m "not data"`; a single test: `python -m pytest tests/test_llm.py::test_name`. Tests marked `live` call the real Gemini API and skip without a key.

## Code layout

- All logic lives in the `daio/` package; `analysis.ipynb` is the single notebook and only imports and demonstrates it, one section per step. Don't put logic in notebook cells that tests can't reach.
- On Colab, the notebook's first cell clones the GitHub repo (`REPO_URL`) and runs `pip install -e`. Code must therefore be pushed before Colab sees it.
- `README.md` is the public face of the GitHub repo: update its roadmap checkboxes and layout section as steps are completed.
- `requirements.txt` is a UTF-8 `pip freeze` dump. Don't regenerate it with PowerShell 5.1's `>` redirect, which writes UTF-16; use `.venv\Scripts\python.exe -m pip freeze | Set-Content -Encoding ascii requirements.txt` (or run `pip freeze > requirements.txt` from Git Bash).
- `*.duckdb` database files are gitignored; treat them as local, regenerable artifacts.

## Stack (from requirements.txt)

- **Orchestration**: LangGraph (`langgraph`, `langgraph-checkpoint`, `langgraph-prebuilt`) on `langchain-core`, with LangSmith for tracing.
- **LLM provider**: Google Gemini via `google-genai`.
- **Data layer**: DuckDB + `sqlglot` (SQL parsing/transpiling), pandas, numpy.
- **Analysis/stats**: scipy, statsmodels.
- **Visualization**: matplotlib, plotly.
- **Data sources**: `kagglehub` for downloading Kaggle datasets.
- **Notebooks**: ipykernel/Jupyter; `.ipynb_checkpoints/` is gitignored.
- **Testing**: pytest.
- **Colab install line**: `!pip install -q -U google-genai duckdb sqlglot langgraph kagglehub` (Colab already ships the rest).

## Repo notes

- `.github/` (currently only editor-extension tooling) is gitignored; un-ignore it if CI workflows are added.
- Current branch is `master`; the intended main branch is `main`.
