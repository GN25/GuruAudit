from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import json
from pathlib import Path
import time

import pandas as pd
from pandas.errors import ParserError
import requests

from .utils import ensure_dir


@dataclass
class PriceStore:
    cache_dir: str
    provider: str
    fallback_provider: str | None = None
    crypto_provider: str | None = None
    crypto_symbol_overrides: dict[str, str] | None = None

    def __post_init__(self) -> None:
        ensure_dir(self.cache_dir)
        ensure_dir(self._crypto_cache_dir())

    def _stooq_symbol(self, symbol: str) -> str:
        cleaned = symbol.lower().strip()
        if "." in cleaned:
            return cleaned
        return f"{cleaned}.us"

    def _stooq_csv(self, symbol: str) -> Path:
        return Path(self.cache_dir) / f"{self._stooq_symbol(symbol)}.csv"

    def _download_stooq(self, symbol: str, max_retries: int = 2, backoff_sec: float = 2.0) -> bool:
        stooq_symbol = self._stooq_symbol(symbol)
        url = f"https://stooq.com/q/d/l/?s={stooq_symbol}&i=d"
        path = self._stooq_csv(symbol)
        for attempt in range(max_retries + 1):
            try:
                resp = requests.get(url, timeout=20)
            except requests.RequestException:
                if attempt < max_retries:
                    time.sleep(backoff_sec * (attempt + 1))
                    continue
                return False
            if resp.status_code == 429 and attempt < max_retries:
                time.sleep(backoff_sec * (attempt + 1))
                continue
            if resp.status_code >= 500 and attempt < max_retries:
                time.sleep(backoff_sec * (attempt + 1))
                continue
            try:
                resp.raise_for_status()
            except requests.HTTPError:
                return False
            if not resp.text.strip():
                return False
            path.write_text(resp.text, encoding="utf-8")
            return True
        return False

    def _load_stooq(self, symbol: str) -> pd.DataFrame:
        path = self._stooq_csv(symbol)
        if not path.exists():
            if not self._download_stooq(symbol):
                return pd.DataFrame()
        try:
            df = pd.read_csv(path)
        except ParserError:
            if not self._download_stooq(symbol):
                return pd.DataFrame()
            try:
                df = pd.read_csv(path)
            except ParserError:
                df = pd.read_csv(path, engine="python", on_bad_lines="skip")
        if "Date" not in df.columns:
            if not self._download_stooq(symbol):
                return pd.DataFrame()
            df = pd.read_csv(path, engine="python", on_bad_lines="skip")
            if "Date" not in df.columns:
                return pd.DataFrame()
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").set_index("Date")
        return df

    def _yahoo_candidates(self, symbol: str) -> list[str]:
        candidates = [symbol]
        if symbol.isalpha() and len(symbol) <= 5:
            candidates.append(f"{symbol}-USD")
        return candidates

    def _load_yahoo(self, symbol: str) -> pd.DataFrame:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise ValueError("yfinance is required for yahoo provider") from exc

        for candidate in self._yahoo_candidates(symbol):
            df = yf.download(candidate, period="max", auto_adjust=False, progress=False)
            if df is None or df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                if df.columns.nlevels >= 2:
                    if "Close" in df.columns.get_level_values(0):
                        tickers = df.columns.get_level_values(1).unique()
                        df = df.xs(tickers[0], axis=1, level=1, drop_level=True)
                    elif "Close" in df.columns.get_level_values(1):
                        tickers = df.columns.get_level_values(0).unique()
                        df = df.xs(tickers[0], axis=1, level=0, drop_level=True)
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = ["_".join([str(x) for x in tup if x]) for tup in df.columns]
            if "Close" not in df.columns:
                continue
            df = df.reset_index()
            if "Date" not in df.columns and "Datetime" in df.columns:
                df = df.rename(columns={"Datetime": "Date"})
            if "Date" not in df.columns:
                continue
            df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
            df = df.sort_values("Date").set_index("Date")
            return df
        return pd.DataFrame()

    def _crypto_cache_dir(self) -> Path:
        return Path(self.cache_dir) / "crypto"

    def _coingecko_list_path(self) -> Path:
        return self._crypto_cache_dir() / "coingecko_coin_list.json"

    def _coingecko_list(self) -> list[dict]:
        path = self._coingecko_list_path()
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        url = "https://api.coingecko.com/api/v3/coins/list"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        path.write_text(json.dumps(data), encoding="utf-8")
        return data

    def _coingecko_lookup(self, symbol: str) -> str | None:
        overrides = self.crypto_symbol_overrides or {}
        override = overrides.get(symbol.upper())
        if override:
            return override
        data = self._coingecko_list()
        matches = [coin for coin in data if str(coin.get("symbol", "")).upper() == symbol.upper()]
        if not matches:
            return None
        exact_id = next((coin for coin in matches if coin.get("id") == symbol.lower()), None)
        if exact_id:
            return str(exact_id.get("id"))
        return str(matches[0].get("id"))

    def _coingecko_csv(self, coin_id: str) -> Path:
        safe_id = coin_id.replace("/", "_")
        return self._crypto_cache_dir() / f"{safe_id}.csv"

    def _load_coingecko(self, symbol: str) -> pd.DataFrame:
        coin_id = self._coingecko_lookup(symbol)
        if not coin_id:
            return pd.DataFrame()
        path = self._coingecko_csv(coin_id)
        if path.exists():
            df = pd.read_csv(path)
            if "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"])
                df = df.sort_values("Date").set_index("Date")
                return df
        url = f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart"
        params = {"vs_currency": "usd", "days": "max"}
        resp = requests.get(url, params=params, timeout=30)
        if resp.status_code != 200:
            return pd.DataFrame()
        payload = resp.json()
        prices = payload.get("prices", [])
        if not prices:
            return pd.DataFrame()
        df = pd.DataFrame(prices, columns=["Timestamp", "Close"])
        df["Date"] = pd.to_datetime(df["Timestamp"], unit="ms").dt.date
        df = df.groupby("Date", as_index=False).last()
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").set_index("Date")
        df[["Close"]].to_csv(path, index=True)
        return df

    def _load_by_provider(self, provider: str, symbol: str) -> pd.DataFrame:
        if provider == "stooq":
            return self._load_stooq(symbol)
        if provider == "yahoo":
            return self._load_yahoo(symbol)
        if provider == "coingecko":
            return self._load_coingecko(symbol)
        raise ValueError(f"Unsupported price provider: {provider}")

    def load_prices(self, symbol: str) -> pd.DataFrame:
        df = self._load_by_provider(self.provider, symbol)
        if df.empty and self.fallback_provider and self.fallback_provider != self.provider:
            df = self._load_by_provider(self.fallback_provider, symbol)
        if df.empty and self.crypto_provider:
            df = self._load_by_provider(self.crypto_provider, symbol)
        return df

    def price_on_or_after(self, symbol: str, target_date: date) -> tuple[float, date] | None:
        df = self.load_prices(symbol)
        if df.empty:
            return None
        idx = df.index.searchsorted(pd.Timestamp(target_date))
        if idx >= len(df.index):
            return None
        row = df.iloc[int(idx)]
        value = row["Close"]
        if hasattr(value, "iloc"):
            value = value.iloc[0]
        try:
            price = float(value)
        except (TypeError, ValueError):
            return None
        actual_date = df.index[int(idx)].date()
        return price, actual_date

    def price_on_or_before(self, symbol: str, target_date: date) -> tuple[float, date] | None:
        df = self.load_prices(symbol)
        if df.empty:
            return None
        idx = df.index.searchsorted(pd.Timestamp(target_date), side="right") - 1
        if idx < 0:
            return None
        row = df.iloc[int(idx)]
        value = row["Close"]
        if hasattr(value, "iloc"):
            value = value.iloc[0]
        try:
            price = float(value)
        except (TypeError, ValueError):
            return None
        actual_date = df.index[int(idx)].date()
        return price, actual_date


def parse_date(value: str | None) -> date:
    if not value:
        return datetime.utcnow().date()
    return datetime.strptime(value, "%Y-%m-%d").date()
