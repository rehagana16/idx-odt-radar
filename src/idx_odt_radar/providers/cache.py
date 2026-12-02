"""Simple file-backed cache with namespace isolation and TTL checks."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path


_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9._-]+")


class FileCache:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _path_for(self, namespace: str, key: str) -> Path:
        safe_ns = _SAFE_KEY_RE.sub("_", namespace)
        safe_key = _SAFE_KEY_RE.sub("_", key)
        return self.root / safe_ns / f"{safe_key}.cache"

    def read_text(
        self,
        namespace: str,
        key: str,
        *,
        max_age_seconds: float | None = None,
    ) -> str | None:
        path = self._path_for(namespace, key)
        if not path.exists():
            return None
        if max_age_seconds is not None:
            age = time.time() - path.stat().st_mtime
            if age > max_age_seconds:
                return None
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            return None

    def write_text(self, namespace: str, key: str, content: str) -> None:
        path = self._path_for(namespace, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
