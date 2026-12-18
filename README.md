# Data Analysis AI Orchestration

A multi-agent system that turns a plain-language business question into a checked answer. Ask something like "Which product categories have the slowest delivery times?" and the system writes the SQL, runs the statistics, builds a chart, and has a Critic agent check the work before it answers.

Built on the [Olist Brazilian e-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), with Google Gemini, DuckDB and LangGraph.

> **Status:** work in progress. Steps 1–2 (LLM wrapper, data layer) are built; see [Roadmap](#roadmap).

## How it works

| Agent | Job |
|---|---|
| **Query** | Writes read-only SQL from the question and the schema; fixes its own SQL errors (up to 2 tries) |
| **Analysis** | Runs pandas/scipy statistics on the result and reports n, effect size, confidence interval and p-value |
| **Visualization** | Picks a chart type from the shape of the data and builds it |
| **Critic** | Runs coded checks (row counts across joins, group sizes, duplicate keys), then reviews the conclusion; can send work back to a specific agent, at most 2–3 rounds |

Agents hand each other typed Pydantic objects, not free text. All LLM calls go through one wrapper, `ask_llm`, which handles retries and counts calls per question.

### Safety

Two independent layers keep agent-written SQL from doing harm:

1. **`safe_query`** parses each query with sqlglot and accepts only a single `SELECT`/`UNION`/`WITH` statement. It rejects write and admin commands anywhere in the query (including inside CTEs), file-reading functions such as `read_csv`, and `query()`, which would run SQL from a string. Results are capped at 5,000 rows and long queries are interrupted.
2. **The database connection** is read-only, has external file access disabled, and has its configuration locked, so even SQL that slipped past the guard couldn't write, read files, or re-enable access.

## Project layout

```
daio/          Python package (imported by the notebook)
  config.py    API key, model and database path (Colab Secrets or .env)
  llm.py       ask_llm: the single LLM wrapper
  data.py      Builds the Olist DuckDB file; opens it read-only and locked down
  sql_guard.py safe_query: the only way SQL reaches the database
  schema.py    Schema catalog (columns, grain, values) and known data traps
tests/         pytest suite
analysis.ipynb Main notebook; runs locally or on Colab
```

## Running it

### On Colab

1. Open `analysis.ipynb` in Colab (File → Open notebook → GitHub).
2. Add `GEMINI_API_KEY` in Colab Secrets (key icon in the sidebar) and turn on Notebook access. Get a free key at [Google AI Studio](https://aistudio.google.com).
3. Run the cells from the top. The first cell clones this repo and installs the package.

### Locally

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; use source .venv/bin/activate elsewhere
pip install -r requirements.txt
pip install -e .
```

Create a `.env` file in the repo root:

```
GEMINI_API_KEY=your-key-here
# Optional: GEMINI_MODEL=gemini-3.8-flash   (default: gemini-3.5-flash-lite)
```

Then open `analysis.ipynb` with the `.venv` kernel. Section 2.1 downloads the dataset (~43 MB) and builds `data/olist.duckdb` on first run.

### Tests

```bash
python -m pytest                 # all tests (live API tests skip without a key)
python -m pytest -m "not live"   # skip tests that call the Gemini API
python -m pytest -m "not data"   # skip tests that need the built Olist database
```

## Roadmap

- [x] 1. Setup: packages, API key, `ask_llm` wrapper
- [x] 2. Data layer: read-only database, schema catalog, SQL guardrails
- [ ] 3. Contracts: Pydantic models for each agent handoff
- [ ] 4. Query agent
- [ ] 5. Analysis agent
- [ ] 6. Visualization agent
- [ ] 7. Critic agent
- [ ] 8. Orchestrator (LangGraph)
- [ ] 9. Eval set with planted traps
- [ ] 10. Gradio UI and polish
