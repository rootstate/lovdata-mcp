from __future__ import annotations

from typing import Iterable

import numpy as np
import psycopg


class PgVectorStore:
    """Minimal pgvector helper for inserts and similarity search."""

    def __init__(self, db_url: str, table: str, dim: int):
        self.db_url = db_url
        self.table = table
        self.dim = dim
        self.conn = psycopg.connect(self.db_url, autocommit=False)

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass

    def clear(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute(f"TRUNCATE TABLE {self.table};")
        self.conn.commit()

    def has_rows(self) -> bool:
        with self.conn.cursor() as cur:
            cur.execute(f"SELECT 1 FROM {self.table} LIMIT 1;")
            return cur.fetchone() is not None

    def _format_vector(self, embedding: np.ndarray) -> str:
        if embedding.shape[-1] != self.dim:
            raise ValueError(
                f"Embedding dim {embedding.shape[-1]} does not match expected {self.dim}"
            )
        return "[" + ",".join(f"{float(x):.6f}" for x in embedding.tolist()) + "]"

    def add(self, embeddings: np.ndarray, metadatas: Iterable[dict]) -> None:
        rows = []
        for emb, meta in zip(embeddings, metadatas):
            rows.append(
                (
                    meta.get("source"),
                    meta.get("law_id"),
                    meta.get("title"),
                    meta.get("date"),
                    meta.get("chunk_id"),
                    meta.get("path"),
                    meta.get("text"),
                    self._format_vector(np.asarray(emb, dtype="float32")),
                )
            )
        if not rows:
            return
        with self.conn.cursor() as cur:
            cur.executemany(
                f"""
                INSERT INTO {self.table}
                (source, law_id, title, date, chunk_id, path, text, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (source, law_id, chunk_id) DO UPDATE
                SET title = EXCLUDED.title,
                    date = EXCLUDED.date,
                    path = EXCLUDED.path,
                    text = EXCLUDED.text,
                    embedding = EXCLUDED.embedding;
                """,
                rows,
            )
        self.conn.commit()

    def search(self, embedding: np.ndarray, top_k: int) -> list[dict]:
        emb_str = self._format_vector(np.asarray(embedding, dtype="float32"))
        with self.conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT source, law_id, title, date, chunk_id, path, text,
                       (embedding <=> %s) AS score
                  FROM {self.table}
              ORDER BY embedding <=> %s
                 LIMIT %s;
                """,
                (emb_str, emb_str, top_k),
            )
            rows = cur.fetchall()
        results = []
        for row in rows:
            source, law_id, title, date, chunk_id, path, text, score = row
            results.append(
                {
                    "source": source,
                    "law_id": law_id,
                    "title": title,
                    "date": date,
                    "chunk_id": chunk_id,
                    "path": path,
                    "text": text,
                    "score": float(score) if score is not None else None,
                }
            )
        return results

    def delete_source(self, source: str) -> None:
        with self.conn.cursor() as cur:
            cur.execute(f"DELETE FROM {self.table} WHERE source = %s;", (source,))
        self.conn.commit()
