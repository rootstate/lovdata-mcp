from __future__ import annotations

from dataclasses import asdict

from fastmcp import FastMCP  # type: ignore

from .config import get_settings
from .ingest import ingest_corpus
from .search import SemanticSearcher

settings = get_settings()
searcher: SemanticSearcher | None = None
server = FastMCP(name="lovdata-mcp")


@server.tool()
async def search_laws(query: str, top_k: int | None = None) -> dict:
    """
    Semantic search over the indexed Lovdata corpus.

    This tool should be used in norwegian for optimal results.

    """
    global searcher
    if searcher is None:
        searcher = SemanticSearcher(settings)
    results = searcher.search(query, top_k=top_k)
    return {"results": results}


@server.tool()
async def refresh_index(force: bool = False) -> dict:
    """Re-download, parse, chunk, and rebuild the vector index."""
    stats = ingest_corpus(settings=settings, force_download=force)
    return asdict(stats)


def main() -> None:
    server.run(transport="streamable-http")


if __name__ == "__main__":
    main()
