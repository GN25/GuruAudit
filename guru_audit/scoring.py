from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ScoringResult:
    creator_metrics: pd.DataFrame
    tier_summary: pd.DataFrame
    calibration_curve: pd.DataFrame


def _min_max(series: pd.Series) -> pd.Series:
    if series.isna().all():
        return pd.Series([np.nan] * len(series), index=series.index)
    lo = series.min()
    hi = series.max()
    if float(hi - lo) == 0.0:
        return pd.Series([0.5] * len(series), index=series.index)
    return (series - lo) / (hi - lo)


def _information_ratio(returns: pd.Series) -> float:
    if returns.empty:
        return float("nan")
    mean = returns.mean()
    std = returns.std(ddof=0)
    if std == 0:
        return float("nan")
    return float(mean / std * np.sqrt(len(returns)))


def compute_metrics(predictions: pd.DataFrame, tier_quantiles: list[float]) -> ScoringResult:
    df = predictions.copy()
    df = df[df["evaluated_at"].notna()]
    if df.empty:
        empty = pd.DataFrame()
        return ScoringResult(empty, empty, empty)

    df["strategy_return"] = np.where(df["direction"] == "up", df["return"], -df["return"])
    df["hit"] = df["hit"].astype(float)

    metrics = (
        df.groupby(["creator_id", "anonymized_id"], as_index=False)
        .agg(
            predictions=("id", "count"),
            hit_rate=("hit", "mean"),
            avg_return=("strategy_return", "mean"),
            info_ratio=("excess_return", _information_ratio),
            conf_count=("confidence", "count"),
        )
        .sort_values("hit_rate", ascending=False)
    )

    conf_df = df[df["confidence"].notna()].copy()
    if not conf_df.empty:
        conf_df["brier"] = (conf_df["confidence"] - conf_df["hit"]) ** 2
        brier = conf_df.groupby(["creator_id"], as_index=False).agg(brier=("brier", "mean"))
        metrics = metrics.merge(brier, on="creator_id", how="left")
    else:
        metrics["brier"] = np.nan

    metrics["hit_norm"] = _min_max(metrics["hit_rate"])
    metrics["ir_norm"] = _min_max(metrics["info_ratio"].replace([np.inf, -np.inf], np.nan))
    metrics["brier_norm"] = _min_max(metrics["brier"])

    has_cal = metrics["brier"].notna().any()
    if has_cal:
        metrics["score"] = 0.5 * metrics["hit_norm"] + 0.3 * metrics["ir_norm"] + 0.2 * (1 - metrics["brier_norm"])
    else:
        metrics["score"] = 0.6 * metrics["hit_norm"] + 0.4 * metrics["ir_norm"]

    metrics = metrics.sort_values("score", ascending=False).reset_index(drop=True)

    if len(metrics) < 3:
        tiers = ["Tier 1"] + ["Tier 2"] * (len(metrics) - 1)
        metrics["tier"] = tiers
    else:
        q_low, q_high = tier_quantiles
        metrics["tier"] = pd.qcut(
            metrics["score"].rank(method="first"),
            q=[0, q_low, q_high, 1],
            labels=["Tier 3", "Tier 2", "Tier 1"],
        )

    tier_summary = (
        metrics.groupby("tier", as_index=False)
        .agg(
            creators=("creator_id", "count"),
            predictions=("predictions", "sum"),
            hit_rate=("hit_rate", "mean"),
            info_ratio=("info_ratio", "mean"),
            avg_return=("avg_return", "mean"),
        )
        .sort_values("tier")
    )

    calibration_curve = pd.DataFrame()
    if not conf_df.empty:
        bins = np.linspace(0.5, 1.0, 6)
        conf_df["bin"] = pd.cut(conf_df["confidence"], bins=bins, include_lowest=True)
        calibration_curve = (
            conf_df.groupby("bin", as_index=False)
            .agg(confidence=("confidence", "mean"), observed=("hit", "mean"), count=("hit", "count"))
        )

    return ScoringResult(metrics, tier_summary, calibration_curve)
