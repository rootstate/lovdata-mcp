from __future__ import annotations

import shutil
import tarfile
from pathlib import Path
from typing import Iterator

import httpx
from tqdm import tqdm

from .config import Settings
from .state import SourceState


def _iter_tar_members_safe(tar: tarfile.TarFile) -> Iterator[tarfile.TarInfo]:
    """Yield members while preventing path traversal."""
    for member in tar:
        member_path = Path(member.name)
        if member_path.is_absolute() or ".." in member_path.parts:
            continue
        yield member


def download_tarball(settings: Settings, state: SourceState) -> dict[str, str | Path | None]:
    """Download the Lovdata tarball with conditional requests."""
    headers: dict[str, str] = {}
    if state.etag:
        headers["If-None-Match"] = state.etag
    if state.last_modified:
        headers["If-Modified-Since"] = state.last_modified

    settings.raw_tar_path = settings.raw_tar_path or Path("gjeldende-lover.tar.bz2")
    Path(settings.raw_tar_path).parent.mkdir(parents=True, exist_ok=True)

    with httpx.Client(follow_redirects=True, timeout=settings.request_timeout) as client:
        response = client.get(settings.source_url, headers=headers)
        if response.status_code == 304:
            return {"status": "not-modified", "path": None}
        response.raise_for_status()
        target = Path(settings.raw_tar_path)
        with target.open("wb") as f:
            for chunk in response.iter_bytes():
                f.write(chunk)
        state.update_from_headers(response.headers)
        state.source_url = settings.source_url
        return {"status": "downloaded", "path": target}


def extract_tarball(tar_path: Path, extract_dir: Path) -> int:
    """Extract tarball contents into extract_dir, returns number of files."""
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    with tarfile.open(tar_path, "r:bz2") as tar:
        members = list(_iter_tar_members_safe(tar))
        for member in tqdm(members, desc="Extracting", unit="file"):
            tar.extract(member, path=extract_dir)
            count += 1
    return count
