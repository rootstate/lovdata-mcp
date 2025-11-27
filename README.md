# lovdata-mcp

FastMCP server that ingests the public Lovdata.no dataset (`/v1/publicData/get/gjeldende-lover.tar.bz2`), chunks XML statutes, builds a vector index, and exposes semantic search tools.

## What this does
- Downloads the latest `gjeldende-lover.tar.bz2` dump (supports ETag/If-None-Match for cheap re-runs).
- Extracts the XML files, parses metadata + body text, and chunks content for retrieval.
- Embeds chunks with a SentenceTransformer model and stores them in a FAISS index with metadata sidecar.
- Serves FastMCP tools for searching and for refreshing the corpus on demand.

## Quickstart
```bash
python -m venv venv
source venv/bin/activate
pip install -e .

# One-time (or scheduled) ingestion
lovdata-ingest

# Start MCP server
lovdata-mcp
```

## Configuration
Environment variables (or `.env`) override defaults; see `lovdata_mcp/config.py` for all options:
- `LOVDATA_SOURCE_URL`: dataset URL (defaults to the public dump).
- `LOVDATA_DATA_DIR`: base data directory (default `data/`).
- `LOVDATA_MODEL_NAME`: embedding model (default `intfloat/multilingual-e5-base` for better Norwegian recall).
- `LOVDATA_EMBEDDING_QUERY_PREFIX` / `LOVDATA_EMBEDDING_PASSAGE_PREFIX`: prefixes for e5-style embeddings (`query:`, `passage:`).
- `LOVDATA_CHUNK_TOKENS` / `LOVDATA_CHUNK_OVERLAP`: chunk sizing.
- `LOVDATA_TOP_K`: default search depth.

## Planned job for updates
`lovdata_ingest` persists a `state.json` with the last ETag/Last-Modified. Running it again will skip download if nothing changed; when headers differ it re-downloads, re-extracts, and rebuilds the index. This can be scheduled (cron/Kubernetes job/etc.) to keep the corpus fresh.

## Dependencies to install
See `pyproject.toml` for the full list. Key ones:
- `fastmcp>=2.13`
- `httpx`, `tqdm`, `lxml`, `pydantic`, `pydantic-settings`, `orjson`
- `sentence-transformers`, `faiss-cpu`, `tiktoken`
- (optional dev) `ruff`, `mypy`

## Caveats
- This repo does not ship the dataset; you must run ingestion to populate `data/`.
- The XML structure can vary; parsing is robust but conservative. Adjust `parser.py` once you inspect a few real files.
- The FastMCP hooks follow 2.13+ APIs; if signatures shift, tweak `server.py`.
