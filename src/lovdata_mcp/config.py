from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration with sane defaults and env overrides."""

    source_url: str = "https://api.lovdata.no/v1/publicData/get/gjeldende-lover.tar.bz2"
    data_dir: Path = Path("data")
    raw_tar_path: Path | None = None
    extract_dir: Path | None = None
    index_path: Path | None = None
    metadata_path: Path | None = None
    state_path: Path | None = None

    model_name: str = "intfloat/multilingual-e5-base"
    embedding_query_prefix: str = "query: "
    embedding_passage_prefix: str = "passage: "
    chunk_tokens: int = 300
    chunk_overlap: int = 60
    top_k: int = 5
    batch_size: int = 32
    request_timeout: float = 120.0
    backend: str = "faiss"  # faiss or pgvector
    db_url: str | None = None
    db_table: str = "law_chunks"

    model_config = SettingsConfigDict(env_prefix="lovdata_", env_file=".env", case_sensitive=False)

    def build_paths(self) -> None:
        """Populate derived paths based on the base data directory."""
        base = Path(self.data_dir)
        self.raw_tar_path = self.raw_tar_path or base / "gjeldende-lover.tar.bz2"
        self.extract_dir = self.extract_dir or base / "xml"
        self.index_path = self.index_path or base / "index.faiss"
        self.metadata_path = self.metadata_path or base / "metadata.jsonl"
        self.state_path = self.state_path or base / "state.json"
        base.mkdir(parents=True, exist_ok=True)
        self.extract_dir.parent.mkdir(parents=True, exist_ok=True)  # type: ignore[arg-type]


def get_settings() -> Settings:
    settings = Settings()
    settings.build_paths()
    return settings
