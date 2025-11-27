from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import Settings, get_settings
from .embeddings import Embedder
from .index_store import VectorIndex


class SemanticSearcher:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.settings.build_paths()
        self.embedder = Embedder(
            self.settings.model_name,
            batch_size=self.settings.batch_size,
            query_prefix=self.settings.embedding_query_prefix,
            passage_prefix=self.settings.embedding_passage_prefix,
        )
        self.index = VectorIndex(Path(self.settings.index_path), Path(self.settings.metadata_path), dim=self.embedder.dimension)

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        if not Path(self.settings.index_path).exists():
            raise FileNotFoundError(f"Missing index at {self.settings.index_path}. Run ingestion first.")
        embedding = self.embedder.encode([query], kind="query")[0]
        return self.index.search(embedding, top_k or self.settings.top_k)
