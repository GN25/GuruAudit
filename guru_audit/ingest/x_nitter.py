from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import feedparser


def fetch_handle_rss(handle: str, nitter_base: str) -> list[dict]:
    url = f"{nitter_base.rstrip('/')}/{handle}/rss"
    feed = feedparser.parse(url)
    entries = []
    for entry in feed.entries:
        published = entry.get("published")
        created = parsedate_to_datetime(published) if published else None
        if not created:
            created = datetime.now(timezone.utc)
        entries.append(
            {
                "post_id": entry.get("id") or entry.get("link"),
                "url": entry.get("link"),
                "created_at": created,
                "text": entry.get("summary", ""),
                "raw": entry,
            }
        )
    return entries
