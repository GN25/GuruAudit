from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso_datetime(value: str) -> datetime:
    value = value.replace("Z", "+00:00")
    return datetime.fromisoformat(value)


def stable_hash_id(source: str, handle: str, salt: str) -> str:
    base = f"{source}:{handle}:{salt}".encode("utf-8")
    digest = hashlib.sha256(base).hexdigest()[:8]
    return f"Guru-{digest.upper()}"
