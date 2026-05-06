from __future__ import annotations

from datetime import datetime, timezone
import time

import requests


def _fetch_listing(
    url: str,
    user_agent: str,
    params: dict[str, str | int],
    max_retries: int = 3,
    backoff_sec: float = 2.0,
) -> tuple[list[dict], str | None]:
    headers = {"User-Agent": user_agent}
    for attempt in range(max_retries + 1):
        try:
            resp = requests.get(url, headers=headers, params=params, timeout=20)
        except requests.RequestException:
            if attempt < max_retries:
                time.sleep(backoff_sec * (attempt + 1))
                continue
            return [], None
        if resp.status_code == 429:
            if attempt < max_retries:
                retry_after = resp.headers.get("Retry-After")
                try:
                    sleep_sec = float(retry_after) if retry_after else backoff_sec * (attempt + 1)
                except ValueError:
                    sleep_sec = backoff_sec * (attempt + 1)
                time.sleep(min(sleep_sec, 30))
                continue
            return [], None
        if resp.status_code >= 500 and attempt < max_retries:
            time.sleep(backoff_sec * (attempt + 1))
            continue
        try:
            resp.raise_for_status()
        except requests.HTTPError:
            return [], None
        data = resp.json().get("data", {})
        return data.get("children", []), data.get("after")
    return [], None


def fetch_user_submissions(
    user: str,
    user_agent: str,
    limit: int = 100,
    max_retries: int = 3,
) -> list[dict]:
    url = f"https://www.reddit.com/user/{user}/submitted.json"
    posts, _ = _fetch_listing(url, user_agent, {"limit": limit}, max_retries=max_retries)
    return posts


def paginate_user_submissions(
    user: str,
    user_agent: str,
    limit: int = 100,
    max_pages: int = 1,
    request_delay_sec: float = 0.0,
    max_retries: int = 3,
) -> list[dict]:
    url = f"https://www.reddit.com/user/{user}/submitted.json"
    after: str | None = None
    results: list[dict] = []
    for _ in range(max_pages):
        params: dict[str, str | int] = {"limit": limit}
        if after:
            params["after"] = after
        posts, after = _fetch_listing(url, user_agent, params, max_retries=max_retries)
        if not posts:
            break
        results.extend(posts)
        if not after:
            break
        if request_delay_sec > 0:
            time.sleep(request_delay_sec)
    return results


def fetch_subreddit_new(subreddit: str, user_agent: str, limit: int = 50) -> list[dict]:
    return fetch_subreddit_listing(subreddit, user_agent, listing="new", limit=limit)


def fetch_subreddit_listing(
    subreddit: str,
    user_agent: str,
    listing: str = "new",
    limit: int = 50,
    time_filter: str | None = None,
    max_retries: int = 3,
) -> list[dict]:
    url = f"https://www.reddit.com/r/{subreddit}/{listing}.json"
    params: dict[str, str | int] = {"limit": limit}
    if listing == "top" and time_filter:
        params["t"] = time_filter
    posts, _ = _fetch_listing(url, user_agent, params, max_retries=max_retries)
    return posts


def paginate_subreddit_listing(
    subreddit: str,
    user_agent: str,
    listing: str = "new",
    limit: int = 50,
    time_filter: str | None = None,
    max_pages: int = 1,
    request_delay_sec: float = 0.0,
    max_retries: int = 3,
) -> list[dict]:
    url = f"https://www.reddit.com/r/{subreddit}/{listing}.json"
    after: str | None = None
    results: list[dict] = []
    for _ in range(max_pages):
        params: dict[str, str | int] = {"limit": limit}
        if listing == "top" and time_filter:
            params["t"] = time_filter
        if after:
            params["after"] = after
        posts, after = _fetch_listing(url, user_agent, params, max_retries=max_retries)
        if not posts:
            break
        results.extend(posts)
        if not after:
            break
        if request_delay_sec > 0:
            time.sleep(request_delay_sec)
    return results


def parse_submission(raw: dict) -> dict:
    data = raw.get("data", {})
    created = datetime.fromtimestamp(float(data.get("created_utc", 0)), tz=timezone.utc)
    text = (data.get("title") or "").strip()
    body = (data.get("selftext") or "").strip()
    full_text = text if not body else f"{text}\n\n{body}"

    return {
        "post_id": data.get("id"),
        "url": f"https://www.reddit.com{data.get('permalink', '')}",
        "created_at": created,
        "text": full_text,
        "author": data.get("author"),
        "raw": data,
    }
