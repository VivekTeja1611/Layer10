# Layer10 — Knowledge Graph over GitHub Issues

Layer10 ingests GitHub issue threads and builds a **temporal knowledge graph** from them. It extracts structured claims (subject → predicate → object triples), grounds each one to an evidence excerpt, and stores everything in a local SQLite database. A FastAPI server and a D3-powered graph explorer let you query, browse, and visually inspect the result.

---

## How it works

```
GitHub Issues API
      │
      ▼
 fetch_corpus.py   →  data/corpus.json
      │
      ▼
   ingest.py  (LLM extraction + NLI validation + symbolic rules)
      │
      ▼
  SQLite DB  (entities, claims, evidence, predicates)
      │
      ├──▶  api.py  (FastAPI REST endpoints)
      │
      └──▶  static/graph.html  (interactive graph explorer)
```

**Three-layer extraction** (in `extractor.py`):
1. **LLM (Azure OpenAI GPT-4o-mini)** — reads text, identifies candidate claims, quotes a grounding excerpt
2. **NLI model (DeBERTa, local)** — checks the excerpt actually entails the claim (optional, can be disabled)
3. **Symbolic validator** — enforces negation/hypothetical/opinion filters and a hard predicate whitelist

---

## Prerequisites

- Python 3.10+
- An Azure OpenAI deployment (GPT-4o-mini or similar)
- A GitHub personal access token (for fetching issues)

---

## Setup

**1. Clone and install dependencies**

```bash
git clone <your-repo-url>
cd layer10
pip install -r requirements.txt
```

The key packages are: `fastapi`, `uvicorn`, `sqlalchemy`, `openai`, `transformers`, `torch`, `requests`, `python-dotenv`, `pytest`.

**2. Create a `.env` file in the project root**

```env
# Azure OpenAI — required for claim extraction and query synthesis
AZURE_OPENAI_API_KEY=your_key_here
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o-mini

# GitHub — required for corpus fetching
GITHUB_TOKEN=ghp_your_token_here
GITHUB_REPO_OWNER=pallets
GITHUB_REPO_NAME=flask

# Optional — defaults to data/graph.db in project root
# DB_PATH=/path/to/your/graph.db
```

---

## Running the pipeline

### Step 1 — Fetch the corpus

Downloads issues (with comments and events) from the target GitHub repo and saves them to `data/corpus.json`.

```bash
python -m src.fetch_corpus
```

This creates `data/corpus.json`. You can point it at any public repo by changing `GITHUB_REPO_OWNER` and `GITHUB_REPO_NAME` in `.env`.

---

### Step 2 — Ingest and extract claims

Processes `corpus.json`, runs the three-layer extraction pipeline, and populates the SQLite database.

```bash
cd src
python ingest.py
```

> **Note:** `ingest.py` currently uses bare imports (no `src.` prefix) so it must be run from inside the `src/` directory. The FastAPI app and tests use `python -m src.*` from the project root.

On first run this will:
- Create `data/graph.db` (or wherever `DB_PATH` points)
- Seed the predicate ontology
- Process every issue in `corpus.json` — issue body, comments, and timeline events
- Print per-issue progress to stdout

The NLI model is **disabled by default** (`nli_enabled=False` in `ingest.py`) because the model download is large. To enable it, change that line to `nli_enabled=True` — it will download the DeBERTa model from HuggingFace on first use.

Re-running ingest is **idempotent** — already-processed artifacts are detected by content hash and skipped.

---

### Step 3 — Start the API server

```bash
uvicorn src.api:app --reload
```

The server starts at `http://localhost:8000`. The graph explorer is served at:

```
http://localhost:8000/static/graph.html
```

---

## Using the Graph Explorer

Open `http://localhost:8000/static/graph.html` in your browser.

**Left rail buttons:**
| Icon | Function |
|------|----------|
| ⌕ | Keyword search + DSL query panel |
| ⚙ | Filters (date, confidence threshold, node limit) |
| ◎ | Node type legend with counts |
| ▶ | Toggle the right detail panel |

**Graph interaction:**
- **Click a node** → opens the DETAIL panel with its type, all incoming/outgoing edges, and associated claims
- **Click a claim row** → fetches full claim detail including evidence cards (author, timestamp, grounding excerpt)
- **Click an edge label** on the graph → highlights that edge and opens the corresponding claim
- **← Back button** → returns to the previous node or claim in the navigation stack
- Nodes are draggable; use +/−/⊙/⤢ toolbar to zoom and fit

**DETAIL panel tabs:**
- `DETAIL` — currently selected node or claim
- `SEARCH` — results from keyword search or DSL query
- `ALL CLAIMS` — full paginated list of all claims in the DB, filterable by name or predicate

**Search (⌕ panel):**
- *Keyword search* — matches against entity names, aliases, and predicate names; returns ranked results
- *DSL query* — use `Subject -> predicate -> Object` syntax with `?` as wildcard:
  ```
  Issue-5916 -> fixes -> ?
  ? -> created_by -> davidism
  Issue-5881 -> ? -> ?
  ```

**Filters (⚙ panel):**
- **Point-in-time** — filter the graph to show only claims valid at a given date
- **Confidence** — hide edges below a confidence threshold (0.0 – 1.0)
- **Node limit** — cap the number of nodes rendered for performance

---

## REST API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/graph` | Graph nodes and edges (active claims); accepts `?at_time=ISO8601` |
| GET | `/graph/neighborhood/{entity_id}` | BFS subgraph up to `?depth=1..3` hops from a node |
| GET | `/entities` | All entities (up to 100) |
| GET | `/claims` | All claims with evidence (up to 500) |
| GET | `/claim/{claim_id}` | Single claim — full detail with evidence excerpts |
| GET | `/retrieve?q=...` | Keyword search returning ranked claim results |
| POST | `/query/dsl` | DSL query — body `{"query": "Subject -> pred -> ?"}` |
| POST | `/claims/{claim_id}/feedback` | Correct a claim — body `{"status": "active/superseded/rejected", "correct_predicate": "..."}` |

---

## Querying from the command line

You can ask natural-language questions directly against the graph without the UI:

```bash
python -m src.query "Who closed issue 5916?"
python -m src.query "What labels does issue 5881 have?"
python -m src.query "Is issue 5934 still open?"
```

This retrieves relevant claims from the DB, prints the context pack, and (if Azure OpenAI is configured) synthesizes a natural-language answer.

---

## Running the tests

```bash
python -m pytest src/test.py -v
```

The test suite validates extraction quality against the 23-issue Flask corpus. All assertions are manually verified against `corpus.json`. Tests require a populated database — run ingest first.

---

## Project structure

```
layer10/
├── src/
│   ├── api.py           # FastAPI app and all REST endpoints
│   ├── db.py            # SQLAlchemy engine setup, DB_PATH resolution
│   ├── models.py        # ORM models: Entity, Claim, Evidence, Artifact, Predicate
│   ├── extractor.py     # Three-layer extraction pipeline (LLM + NLI + symbolic)
│   ├── ingest.py        # Main ingestion pipeline — reads corpus, calls extractor
│   ├── resolver.py      # Entity canonicalization and claim deduplication/superseding
│   ├── retrieval.py     # Keyword search with 2-hop BFS expansion
│   ├── query.py         # CLI query interface with LLM synthesis
│   ├── fetch_corpus.py  # GitHub Issues → corpus.json
│   ├── utils.py         # generate_hash helper
│   └── test.py          # Integration test suite (pytest)
├── static/
│   └── graph.html       # Self-contained D3 graph explorer UI
├── data/
│   ├── corpus.json      # Fetched GitHub issues (generated by fetch_corpus)
│   └── graph.db         # SQLite knowledge graph (generated by ingest)
└── .env                 # API keys and config (not committed)
```

---

## Key design notes

**Bitemporal tracking** — Every claim has `valid_from` / `valid_to` timestamps (when it was true in the real world) and `asserted_at` (when the source artifact was written). This lets you query the graph at any point in time and get historically accurate answers.

**Claim superseding** — Single-value predicates (e.g. `assigned_to`, `status`) automatically supersede older claims when a new one is asserted. Multi-value predicates (e.g. `has_label`, `mentions`) accumulate — multiple can be true simultaneously.

**Predicate whitelist** — Both the extractor and the resolver enforce the same hard whitelist of allowed predicates. Any claim with an out-of-whitelist predicate is rejected before it reaches the DB.

**Entity canonicalization** — Users and Issues are matched by exact name only (a typo never merges two people). Concepts are fuzzy-matched using difflib to consolidate near-duplicates like "session" / "sessions".