from __future__ import annotations

import re
from datetime import datetime, timedelta

from ..models import PredictionCandidate

TICKER_RE = re.compile(r"\$([A-Z]{1,5})")
PERCENT_RE = re.compile(r"(\d{1,3})\s*%")
DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")

UP_WORDS = {
    "buy",
    "long",
    "bullish",
    "up",
    "breakout",
    "accumulate",
    "overweight",
    "rally",
    "moon",
}

DOWN_WORDS = {
    "sell",
    "short",
    "bearish",
    "down",
    "dump",
    "underweight",
    "collapse",
    "crash",
}

CONF_WORDS = {
    "high confidence": 0.7,
    "medium confidence": 0.6,
    "low confidence": 0.55,
}


def _extract_direction(text: str) -> str | None:
    lowered = text.lower()
    up_hits = sum(1 for w in UP_WORDS if w in lowered)
    down_hits = sum(1 for w in DOWN_WORDS if w in lowered)
    if up_hits > down_hits:
        return "up"
    if down_hits > up_hits:
        return "down"
    return None


def _extract_confidence(text: str) -> float | None:
    match = PERCENT_RE.search(text)
    if match:
        value = float(match.group(1)) / 100.0
        return max(0.51, min(value, 0.99))
    lowered = text.lower()
    for phrase, conf in CONF_WORDS.items():
        if phrase in lowered:
            return conf
    return None


def _extract_horizon_days(text: str, created_at: datetime, default_horizon_days: int) -> int:
    lowered = text.lower()
    match = re.search(r"in\s+(\d{1,3})\s+days", lowered)
    if match:
        return int(match.group(1))
    match = re.search(r"in\s+(\d{1,3})\s+weeks", lowered)
    if match:
        return int(match.group(1)) * 7
    match = re.search(r"in\s+(\d{1,3})\s+months", lowered)
    if match:
        return int(match.group(1)) * 30
    match = DATE_RE.search(text)
    if match:
        try:
            target = datetime.strptime(match.group(1), "%Y-%m-%d")
            delta = (target.date() - created_at.date()).days
            if delta > 0:
                return delta
        except ValueError:
            pass
    return default_horizon_days


def extract_predictions(
    text: str,
    created_at: datetime,
    default_horizon_days: int,
) -> list[PredictionCandidate]:
    direction = _extract_direction(text)
    if not direction:
        return []
    confidence = _extract_confidence(text)
    horizon_days = _extract_horizon_days(text, created_at, default_horizon_days)
    eval_date = created_at + timedelta(days=horizon_days)
    symbols = {m.group(1) for m in TICKER_RE.finditer(text)}

    candidates: list[PredictionCandidate] = []
    for symbol in symbols:
        candidates.append(
            PredictionCandidate(
                symbol=symbol,
                direction=direction,
                confidence=confidence,
                horizon_days=horizon_days,
                created_at=created_at,
                eval_date=eval_date,
            )
        )
    return candidates
