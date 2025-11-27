from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from tqdm import tqdm

from .chunking import chunk_text
from .config import Settings, get_settings
from .data_fetcher import download_tarball, extract_tarball
from .embeddings import Embedder
from .index_store import VectorIndex
from .parser import LawDocument, iter_documents
from .pgvector_store import PgVectorStore
from .state import SourceState


@dataclass
class IngestStats:
    downloaded: bool
    extracted_files: int
    chunks_indexed: int
    indexed_at: str


def ingest_corpus(settings: Settings | None = None, force_download: bool = False) -> IngestStats:
    settings = settings or get_settings()
    settings.build_paths()

    state = SourceState.load(Path(settings.state_path))  # type: ignore[arg-type]
    download_result = download_tarball(settings, state)

    tar_path = download_result.get("path") or settings.raw_tar_path
    downloaded = download_result["status"] == "downloaded"

    if tar_path is None or not Path(tar_path).exists():
        raise FileNotFoundError(f"Expected tarball at {tar_path}; run with --force to re-download.")

    embedder = Embedder(
        settings.model_name,
        batch_size=settings.batch_size,
        query_prefix=settings.embedding_query_prefix,
        passage_prefix=settings.embedding_passage_prefix,
    )
    use_pg = settings.backend.lower() == "pgvector" and settings.db_url
    pg_store = PgVectorStore(settings.db_url, settings.db_table, dim=embedder.dimension) if use_pg else None  # type: ignore[arg-type]
    index = VectorIndex(Path(settings.index_path), Path(settings.metadata_path), dim=embedder.dimension) if not use_pg else None

    if not downloaded and not force_download:
        if use_pg and pg_store and pg_store.has_rows():
            indexed_at = datetime.now(timezone.utc).isoformat()
            state.indexed_at = indexed_at
            state.save(Path(settings.state_path))  # type: ignore[arg-type]
            return IngestStats(downloaded=False, extracted_files=0, chunks_indexed=0, indexed_at=indexed_at)
        if not use_pg and Path(settings.index_path).exists():
            indexed_at = datetime.now(timezone.utc).isoformat()
            state.indexed_at = indexed_at
            state.save(Path(settings.state_path))  # type: ignore[arg-type]
            return IngestStats(downloaded=False, extracted_files=0, chunks_indexed=0, indexed_at=indexed_at)

    extracted_files = extract_tarball(Path(tar_path), Path(settings.extract_dir))

    if use_pg and pg_store:
        pg_store.clear()

    chunk_count = 0
    batch_texts: list[str] = []
    batch_meta: list[dict] = []

    for doc in tqdm(iter_documents(Path(settings.extract_dir)), desc="Indexing documents"):
        for chunk_num, chunk in enumerate(
            chunk_text(doc.text, chunk_tokens=settings.chunk_tokens, chunk_overlap=settings.chunk_overlap)
        ):
            metadata = {
                "law_id": doc.law_id,
                "title": doc.title,
                "date": doc.date,
                "chunk_id": chunk_num,
                "path": doc.path,
                "text": chunk,
            }
            chunk_with_title = f"{doc.title}\n{chunk}" if doc.title else chunk
            batch_texts.append(chunk_with_title)
            batch_meta.append(metadata)
            if len(batch_texts) >= settings.batch_size:
                embeddings = embedder.encode(batch_texts)
                if use_pg and pg_store:
                    pg_store.add(embeddings, batch_meta)
                elif index:
                    index.add(embeddings, batch_meta)
                chunk_count += len(batch_texts)
                batch_texts.clear()
                batch_meta.clear()

    if batch_texts:
        embeddings = embedder.encode(batch_texts)
        if use_pg and pg_store:
            pg_store.add(embeddings, batch_meta)
        elif index:
            index.add(embeddings, batch_meta)
        chunk_count += len(batch_texts)

    if index:
        index.save()
    if pg_store:
        pg_store.close()

    indexed_at = datetime.now(timezone.utc).isoformat()
    state.indexed_at = indexed_at
    state.save(Path(settings.state_path))  # type: ignore[arg-type]

    return IngestStats(
        downloaded=downloaded,
        extracted_files=extracted_files,
        chunks_indexed=chunk_count,
        indexed_at=indexed_at,
    )


def cli() -> None:
    parser = argparse.ArgumentParser(description="Ingest Lovdata dump into a vector index.")
    parser.add_argument("--force", action="store_true", help="Force re-download even if ETag unchanged.")
    args = parser.parse_args()
    stats = ingest_corpus(force_download=args.force)
    print(json.dumps(asdict(stats), indent=2))


if __name__ == "__main__":
    cli()
