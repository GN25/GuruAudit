from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class PredictionCandidate:
    symbol: str
    direction: str
    confidence: float | None
    horizon_days: int
    created_at: datetime
    eval_date: datetime
