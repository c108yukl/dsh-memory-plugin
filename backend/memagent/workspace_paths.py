"""Map host-derived workspace keys to local database paths."""
from __future__ import annotations

import re
import stat
from pathlib import Path


def _require_local(path: Path) -> Path:
    # Inspect each entry without following links. A missing entry may be created
    # concurrently by the other bridge process as it opens the same workspace.
    try:
        attrs = path.lstat()
    except FileNotFoundError:
        return path
    if stat.S_ISLNK(attrs.st_mode) or (
        getattr(attrs, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError("invalid workspace database path")
    return path


def workspace_root(db_path: str) -> Path:
    base = Path(db_path).resolve()
    return _require_local(base.with_name(base.name + ".workspaces"))


def workspace_path(db_path: str, key: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{64}", key or ""):
        raise ValueError("invalid workspace key")
    directory = _require_local(workspace_root(db_path) / key)
    return _require_local(directory / "memory.db")
