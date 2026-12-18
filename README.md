# Product Catalog Research Agent

Conversational catalog research agent built with `langchain==1.0.4` (`create_agent`) and `langgraph==1.0.3` on top of the read-only `CatalogService` and `data/products.json`.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure environment variables:

```bash
cp .env.example .env
```

Edit `.env` and set your API key for the selected provider (`gemini` by default, or `groq` / `openrouter`):

```env
LLM_PROVIDER=gemini
LLM_MODEL=gemini-2.5-flash
GOOGLE_API_KEY=your_google_api_key_here
```

*(Local embeddings use `fastembed` with `BAAI/bge-small-en-v1.5` and download automatically on first run.)*

## Run

Start the interactive CLI:

```bash
python cli.py
```

Run the 20-query hybrid search evaluation (`eval/queries.json`):

```bash
python scripts/run_eval.py
```

Run the automated test suite:

```bash
pytest -v
```

Re-record the 3 live demo transcripts under `demos/`:

```bash
python scripts/run_demos.py
```

## Project layout

- `catalog/service.py`, `data/products.json` — read-only starter kit (unmodified)
- `product_agent/` — boundary adapter, hybrid search, `AgentState` + `add_shortlist_items` reducer, 2,000-char formatter, 4 tools, middleware, and `create_agent` wiring
- `scripts/` — evaluation (`run_eval.py`) and demo transcript generator (`run_demos.py`)
- `tests/` — unit and behavior tests
- `demos/` — recorded transcripts and `demo-video.mp4`
- `WRITEUP.md` — technical write-up
