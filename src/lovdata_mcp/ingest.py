from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List
from urllib.parse import urlparse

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

    def _source_tag(url: str) -> str:
        name = Path(urlparse(url).path).name or "source"
        return Path(Path(name).stem).stem  # drop .bz2/.tar.bz2

    source_urls: List[str] = []
    if settings.source_url:
        source_urls = [u.strip() for u in str(settings.source_url).split(",") if u.strip()]
    if not source_urls:
        raise ValueError("No source URLs provided.")

    embedder = Embedder(
        settings.model_name,
        batch_size=settings.batch_size,
        query_prefix=settings.embedding_query_prefix,
        passage_prefix=settings.embedding_passage_prefix,
    )
    use_pg = settings.backend.lower() == "pgvector" and settings.db_url
    pg_store = PgVectorStore(settings.db_url, settings.db_table, dim=embedder.dimension) if use_pg else None  # type: ignore[arg-type]
    index = VectorIndex(Path(settings.index_path), Path(settings.metadata_path), dim=embedder.dimension) if not use_pg else None

    total_downloaded = False
    total_extracted = 0
    total_chunks = 0
    indexed_at = datetime.now(timezone.utc).isoformat()

    for url in source_urls:
        tag = _source_tag(url)
        base_dir = Path(settings.data_dir)
        tar_path = base_dir / f"{tag}.tar.bz2"
        extract_dir = base_dir / "xml" / tag
        state_path = base_dir / f"state_{tag}.json"

        # mutate settings for helper functions
        settings.source_url = url
        settings.raw_tar_path = tar_path
        settings.extract_dir = extract_dir
        settings.state_path = state_path

        state = SourceState.load(state_path)
        download_result = download_tarball(settings, state)
        total_downloaded = total_downloaded or download_result["status"] == "downloaded"
        tar_to_use = download_result.get("path") or tar_path

        if tar_to_use is None or not Path(tar_to_use).exists():
            raise FileNotFoundError(f"Expected tarball at {tar_to_use}; run with --force to re-download.")

        if download_result["status"] == "not-modified" and not force_download:
            continue

        extracted_files = extract_tarball(Path(tar_to_use), extract_dir)
        total_extracted += extracted_files

        if use_pg and pg_store and force_download:
            pg_store.delete_source(tag)

        batch_texts: list[str] = []
        batch_meta: list[dict] = []

        for doc in tqdm(iter_documents(extract_dir), desc=f"Indexing documents ({tag})"):
            for chunk_num, chunk in enumerate(
                chunk_text(doc.text, chunk_tokens=settings.chunk_tokens, chunk_overlap=settings.chunk_overlap)
            ):
                metadata = {
                    "source": tag,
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
                    total_chunks += len(batch_texts)
                    batch_texts.clear()
                    batch_meta.clear()

        if batch_texts:
            embeddings = embedder.encode(batch_texts)
            if use_pg and pg_store:
                pg_store.add(embeddings, batch_meta)
            elif index:
                index.add(embeddings, batch_meta)
            total_chunks += len(batch_texts)

        state.indexed_at = indexed_at
        state.save(state_path)

    if index:
        index.save()
    if pg_store:
        pg_store.close()

    return IngestStats(
        downloaded=total_downloaded,
        extracted_files=total_extracted,
        chunks_indexed=total_chunks,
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
