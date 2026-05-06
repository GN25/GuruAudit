from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable

import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.dates as mdates

from .prices import PriceStore
from .utils import ensure_dir


@dataclass
class PortfolioGifResult:
    output_path: Path
    trade_count: int
    date_count: int


def _compute_trade_returns(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["created_at"] = pd.to_datetime(work["created_at"], errors="coerce")
    work["eval_date"] = pd.to_datetime(work["eval_date"], errors="coerce")
    work = work.dropna(subset=["created_at", "eval_date", "price_at_t0", "price_at_eval"])
    work["direction"] = work["direction"].str.lower()
    work["raw_return"] = (work["price_at_eval"] - work["price_at_t0"]) / work["price_at_t0"]
    work["trade_return"] = np.where(work["direction"] == "down", -work["raw_return"], work["raw_return"])
    return work


def _aggregate_by_eval_date(df: pd.DataFrame) -> pd.DataFrame:
    daily = (
        df.groupby(df["eval_date"].dt.date, as_index=False)
        .agg(trades=("id", "count"), pnl=("trade_return", "sum"))
        .sort_values("eval_date")
    )
    daily["equity"] = 1.0 + daily["pnl"].cumsum()
    return daily


def _build_return_pool(
    symbol: str,
    horizon_days: int,
    store: PriceStore,
) -> np.ndarray | None:
    df = store.load_prices(symbol)
    if df.empty or "Close" not in df.columns:
        return None
    closes = pd.to_numeric(df["Close"], errors="coerce").dropna().values
    if len(closes) <= horizon_days:
        return None
    returns = (closes[horizon_days:] - closes[:-horizon_days]) / closes[:-horizon_days]
    return returns.astype(float)


def _build_return_pools_from_prices(
    trade_symbols: list[str],
    store: PriceStore,
    horizon_days: int,
) -> dict[str, np.ndarray]:
    unique_symbols = sorted(set(trade_symbols))
    return_pools: dict[str, np.ndarray] = {}
    for symbol in unique_symbols:
        pool = _build_return_pool(symbol, horizon_days, store)
        if pool is not None and len(pool) > 0:
            return_pools[symbol] = pool
    return return_pools


def _build_return_pools_from_trades(df: pd.DataFrame) -> dict[str, np.ndarray]:
    return_pools: dict[str, np.ndarray] = {}
    if df.empty or "trade_return" not in df.columns:
        return return_pools
    grouped = df.groupby("symbol")
    for symbol, group in grouped:
        returns = pd.to_numeric(group["trade_return"], errors="coerce").dropna().values
        if len(returns) > 0:
            return_pools[str(symbol)] = returns.astype(float)
    return return_pools


def _build_mc_curves(
    trade_symbols: list[str],
    trade_dates: list[date],
    date_to_indices: dict[date, list[int]],
    return_pools: dict[str, np.ndarray],
    mc_paths: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    asset_pool = [symbol for symbol in trade_symbols if symbol in return_pools]
    if not asset_pool:
        return np.empty((0, len(date_to_indices)))

    curves = []
    for _ in range(mc_paths):
        trade_returns = []
        for _ in trade_symbols:
            symbol = rng.choice(asset_pool)
            pool = return_pools[symbol]
            trade_returns.append(float(rng.choice(pool)))
        daily_pnl = []
        for d in trade_dates:
            idxs = date_to_indices[d]
            daily_pnl.append(sum(trade_returns[i] for i in idxs))
        equity = 1.0 + np.cumsum(daily_pnl)
        curves.append(equity)
    return np.asarray(curves)


def _select_trade_sample(df: pd.DataFrame, max_trades: int | None) -> pd.DataFrame:
    if not max_trades or max_trades <= 0 or len(df) <= max_trades:
        return df
    return df.sort_values("eval_date").tail(max_trades)


def render_portfolio_gif(
    df: pd.DataFrame,
    store: PriceStore,
    horizon_days: int,
    output_path: str | Path,
    mc_paths: int = 100,
    seed: int = 42,
    max_trades: int | None = 500,
    max_frames: int = 200,
    fps: int = 12,
    mc_source: str = "auto",
) -> PortfolioGifResult:
    work = _compute_trade_returns(df)
    if work.empty:
        raise ValueError("No evaluated predictions with prices available")

    work = _select_trade_sample(work, max_trades)
    daily = _aggregate_by_eval_date(work)
    if daily.empty:
        raise ValueError("No daily aggregated results available")

    trade_symbols = work["symbol"].astype(str).tolist()
    trade_dates = daily["eval_date"].tolist()
    date_to_indices: dict[date, list[int]] = {}
    trade_eval_dates = work["eval_date"].dt.date.tolist()
    for idx, d in enumerate(trade_eval_dates):
        date_to_indices.setdefault(d, []).append(idx)

    mc_source = (mc_source or "auto").lower()
    if mc_source not in {"auto", "prices", "trades"}:
        raise ValueError("mc_source must be one of: auto, prices, trades")

    mc_label = "Monte Carlo"
    return_pools: dict[str, np.ndarray] = {}
    if mc_source in {"auto", "prices"}:
        return_pools = _build_return_pools_from_prices(trade_symbols, store, horizon_days)
        if return_pools:
            mc_label = "Monte Carlo (prices)"

    if not return_pools and mc_source in {"auto", "trades"}:
        return_pools = _build_return_pools_from_trades(work)
        if return_pools:
            mc_label = "Monte Carlo (trades)"

    mc_curves = _build_mc_curves(
        trade_symbols,
        trade_dates,
        date_to_indices,
        return_pools,
        mc_paths,
        seed,
    )

    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    plt.style.use("seaborn-v0_8-darkgrid")
    fig, (ax_main, ax_diff) = plt.subplots(
        2,
        1,
        figsize=(8, 6.5),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    dates = pd.to_datetime(daily["eval_date"]).tolist()
    actual = daily["equity"].to_numpy()

    if mc_curves.size:
        mc_mean = mc_curves.mean(axis=0)
    else:
        mc_mean = np.full_like(actual, np.nan, dtype=float)

    total_frames = len(dates)
    frame_step = max(1, math.ceil(total_frames / max_frames))
    frame_indices = list(range(1, total_frames + 1, frame_step))
    if frame_indices[-1] != total_frames:
        frame_indices.append(total_frames)

    actual_line, = ax_main.plot([], [], color="#111111", lw=2, label="Recommendations")
    mc_path_lines = []
    if mc_curves.size:
        for _ in range(mc_curves.shape[0]):
            line, = ax_main.plot([], [], color="#2E6CE6", lw=0.8, alpha=0.18)
            mc_path_lines.append(line)
    mc_line, = ax_main.plot([], [], color="#0047FF", lw=2.2, linestyle="-", label=f"{mc_label} mean")
    label_text = ax_main.text(0.02, 0.95, "", transform=ax_main.transAxes, va="top")

    diff_line, = ax_diff.plot([], [], color="#0047FF", lw=1.6, label="Recommendations - MC mean")
    zero_line = ax_diff.axhline(0.0, color="#999999", lw=1, linestyle="--")

    ax_main.set_title("Portfolio Evolution: Recommendations vs Monte Carlo")
    ax_main.set_ylabel("Equity (start = 1.0)")
    ax_main.legend(loc="lower right")

    ax_diff.set_xlabel("Evaluation date")
    ax_diff.set_ylabel("Rec - MC")
    ax_diff.legend(loc="upper right")
    ax_diff.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()

    def init() -> tuple:
        ax_main.set_xlim(dates[0], dates[-1])
        if mc_curves.size:
            y_min = np.nanmin([actual.min(), mc_curves.min()])
            y_max = np.nanmax([actual.max(), mc_curves.max()])
        else:
            y_min = actual.min()
            y_max = actual.max()
        padding = max(0.05, 0.1 * (y_max - y_min))
        ax_main.set_ylim(y_min - padding, y_max + padding)

        diff = actual - mc_mean
        if np.all(np.isnan(diff)):
            d_min, d_max = -0.1, 0.1
        else:
            d_min = float(np.nanmin(diff))
            d_max = float(np.nanmax(diff))
        d_pad = max(0.02, 0.2 * (d_max - d_min))
        ax_diff.set_ylim(d_min - d_pad, d_max + d_pad)
        return (actual_line, mc_line, diff_line, label_text, zero_line)

    def update(frame_idx: int) -> tuple:
        idx = frame_idx
        actual_line.set_data(dates[:idx], actual[:idx])
        if mc_curves.size:
            for line, curve in zip(mc_path_lines, mc_curves):
                line.set_data(dates[:idx], curve[:idx])
        mc_line.set_data(dates[:idx], mc_mean[:idx])
        diff_line.set_data(dates[:idx], (actual - mc_mean)[:idx])
        label_text.set_text(f"Trades: {int(daily['trades'][:idx].sum())} | Equity: {actual[idx-1]:.2f}")
        return (actual_line, mc_line, diff_line, label_text, zero_line)

    anim = FuncAnimation(fig, update, frames=frame_indices, init_func=init, blit=False, repeat=False)
    anim.save(output_path, writer=PillowWriter(fps=fps))
    plt.close(fig)

    return PortfolioGifResult(output_path=output_path, trade_count=len(work), date_count=len(daily))
