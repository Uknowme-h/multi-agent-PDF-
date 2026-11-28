"""PDF file storage on local disk (a Docker volume in compose).

Layout: {STORAGE_DIR}/{document_id}/v{version}.pdf. Files are write-once: an existing
version is never overwritten, which is what keeps uploaded originals intact.
"""

import uuid
from pathlib import Path

from app.core.config import get_settings


def version_path(document_id: uuid.UUID, version: int) -> Path:
    return get_settings().storage_dir / str(document_id) / f"v{version}.pdf"


def write_version(document_id: uuid.UUID, version: int, data: bytes) -> Path:
    path = version_path(document_id, version)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as fh:  # "x" fails if the file already exists
        fh.write(data)
    return path


def read_file(path: str | Path) -> bytes:
    return Path(path).read_bytes()
