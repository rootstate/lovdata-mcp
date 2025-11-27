from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


@dataclass
class SourceState:
    etag: str | None = None
    last_modified: str | None = None
    source_url: str | None = None
    indexed_at: str | None = None

    @classmethod
    def load(cls, path: Path) -> "SourceState":
        if not path.exists():
            return cls()
        data = json.loads(path.read_text())
        return cls(**data)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    def update_from_headers(self, headers: dict[str, Any]) -> None:
        self.etag = headers.get("ETag") or self.etag
        self.last_modified = headers.get("Last-Modified") or self.last_modified
