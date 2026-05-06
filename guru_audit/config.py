from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_TEXT = """
database_path: "data/guru_audit.db"
anonymization_salt: "change-me"
default_horizon_days: 30
backtest_min_age_days: 30

tier_quantiles:
  - 0.2
  - 0.8

sources:
  x:
    enabled: true
    nitter_base: "https://nitter.net"
    handles:
      - "example_handle"
  reddit:
    enabled: true
    user_agent: "GuruAuditBot/0.1 (contact: you@example.com)"
    listing: "top"
    listings:
      - "top"
    time_filter: "all"
    limit: 25
    max_pages: 2
    request_delay_sec: 0.5
    max_retries: 3
    users:
      - "example_user"
    subreddits: []

price_source:
  provider: "stooq"
  fallback_provider: "yahoo"
  crypto_provider: "coingecko"
  crypto_symbol_overrides:
    BTC: "bitcoin"
    ETH: "ethereum"
    SOL: "solana"
    DOGE: "dogecoin"
    SHIB: "shiba-inu"
    XRP: "ripple"
    ADA: "cardano"
    AVAX: "avalanche-2"
    LINK: "chainlink"
    MATIC: "matic-network"
    DOT: "polkadot"
    BNB: "binancecoin"
    LTC: "litecoin"
    BCH: "bitcoin-cash"
    UNI: "uniswap"
    ARB: "arbitrum"
    OP: "optimism"
    TON: "toncoin"
    TRX: "tron"
  cache_dir: "data/prices"

benchmark_symbol: "SPY"

report:
  output_dir: "reports/latest"
  title: "Fake Guru Accuracy Audit"
  style: "quant"
"""


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def write_default_config(path: str | Path) -> None:
    Path(path).write_text(DEFAULT_CONFIG_TEXT.strip() + "\n", encoding="utf-8")
