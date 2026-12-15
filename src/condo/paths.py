"""Where the local store lives."""

from __future__ import annotations

import os
from pathlib import Path


def data_dir() -> Path:
    path = Path(os.environ.get("CONDO_DATA_DIR", "data"))
    path.mkdir(parents=True, exist_ok=True)
    return path
