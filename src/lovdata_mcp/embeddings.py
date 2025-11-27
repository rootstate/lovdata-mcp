from __future__ import annotations

from typing import Iterable, Literal

import numpy as np


class Embedder:
    """Thin wrapper around SentenceTransformer to allow lazy loading."""

    def __init__(
        self,
        model_name: str,
        batch_size: int = 32,
        query_prefix: str = "query: ",
        passage_prefix: str = "passage: ",
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self._model = None

    def _load(self) -> None:
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._model = SentenceTransformer(self.model_name)

    @property
    def dimension(self) -> int:
        self._load()
        return int(self._model.get_sentence_embedding_dimension())  # type: ignore[return-value]

    def encode(
        self, texts: Iterable[str], kind: Literal["query", "passage"] = "passage"
    ) -> np.ndarray:
        self._load()
        prefix = self.query_prefix if kind == "query" else self.passage_prefix
        prefixed = [f"{prefix}{t}" for t in texts]
        return np.array(
            self._model.encode(
                prefixed,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ),
            dtype="float32",
        )
