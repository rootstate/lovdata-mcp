from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import faiss  # type: ignore
import numpy as np


class VectorIndex:
    def __init__(self, index_path: Path, metadata_path: Path, dim: int):
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.dim = dim
        self._index: faiss.Index = faiss.IndexFlatIP(dim)  # noqa: SLF001
        self._metadata: list[dict] = []

        if self.index_path.exists() and self.metadata_path.exists():
            self._load()

    def _load(self) -> None:
        self._index = faiss.read_index(str(self.index_path))
        with self.metadata_path.open() as f:
            self._metadata = [json.loads(line) for line in f]

    def add(self, embeddings: np.ndarray, metadatas: Iterable[dict]) -> None:
        arr = np.asarray(embeddings, dtype="float32")
        self._index.add(arr)
        self._metadata.extend(list(metadatas))

    def save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self.index_path))
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with self.metadata_path.open("w") as f:
            for item in self._metadata:
                f.write(json.dumps(item) + "\n")

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[dict]:
        query = np.asarray(query_embedding, dtype="float32")[None, :]
        scores, indices = self._index.search(query, top_k)
        results: list[dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or idx >= len(self._metadata):
                continue
            payload = self._metadata[int(idx)].copy()
            payload["score"] = float(score)
            results.append(payload)
        return results
