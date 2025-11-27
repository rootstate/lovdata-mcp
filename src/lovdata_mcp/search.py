from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import Settings, get_settings
from .embeddings import Embedder
from .index_store import VectorIndex
from .pgvector_store import PgVectorStore


class SemanticSearcher:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.settings.build_paths()
        self.use_pg = self.settings.backend.lower() == "pgvector" and self.settings.db_url
        self.embedder = Embedder(
            self.settings.model_name,
            batch_size=self.settings.batch_size,
            query_prefix=self.settings.embedding_query_prefix,
            passage_prefix=self.settings.embedding_passage_prefix,
        )
        self.index = (
            VectorIndex(
                Path(self.settings.index_path),
                Path(self.settings.metadata_path),
                dim=self.embedder.dimension,
            )
            if not self.use_pg
            else None
        )
        self.pg_store = (
            PgVectorStore(self.settings.db_url, self.settings.db_table, dim=self.embedder.dimension)  # type: ignore[arg-type]
            if self.use_pg
            else None
        )

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        if self.use_pg and self.pg_store:
            if not self.pg_store.has_rows():
                raise FileNotFoundError("No vectors found in Postgres. Run ingestion first.")
        elif not self.use_pg and not Path(self.settings.index_path).exists():
            raise FileNotFoundError(
                f"Missing index at {self.settings.index_path}. Run ingestion first."
            )
        embedding = self.embedder.encode([query], kind="query")[0]
        if self.use_pg and self.pg_store:
            return self.pg_store.search(embedding, top_k or self.settings.top_k)
        if self.index:
            return self.index.search(embedding, top_k or self.settings.top_k)
        return []
