from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .scoring import ScoringResult
from .utils import ensure_dir


def _format_pct(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{value * 100:.1f}%"


def _save_plot(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_hit_rate_by_tier(tier_summary: pd.DataFrame, out_dir: Path) -> str:
    if tier_summary.empty:
        return ""
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=tier_summary, x="tier", y="hit_rate", ax=ax)
    ax.set_title("Hit Rate by Tier")
    ax.set_ylabel("Hit Rate")
    path = out_dir / "hit_rate_by_tier.png"
    _save_plot(fig, path)
    return str(path)


def plot_info_ratio_by_tier(tier_summary: pd.DataFrame, out_dir: Path) -> str:
    if tier_summary.empty:
        return ""
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=tier_summary, x="tier", y="info_ratio", ax=ax)
    ax.set_title("Information Ratio by Tier")
    ax.set_ylabel("Information Ratio")
    path = out_dir / "info_ratio_by_tier.png"
    _save_plot(fig, path)
    return str(path)


def plot_calibration(calibration_curve: pd.DataFrame, out_dir: Path) -> str:
    if calibration_curve.empty:
        return ""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([0.5, 1.0], [0.5, 1.0], linestyle="--", color="gray")
    ax.plot(calibration_curve["confidence"], calibration_curve["observed"], marker="o")
    ax.set_title("Calibration Curve")
    ax.set_xlabel("Predicted Confidence")
    ax.set_ylabel("Observed Accuracy")
    path = out_dir / "calibration_curve.png"
    _save_plot(fig, path)
    return str(path)


def render_report(
    result: ScoringResult,
    title: str,
    output_dir: str,
    sources: list[str],
    horizon_days: int,
    generated_at: str | None = None,
) -> Path:
    output_path = Path(output_dir)
    figs_dir = ensure_dir(output_path / "figs")

    if generated_at is None:
        generated_at = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    hit_plot = plot_hit_rate_by_tier(result.tier_summary, figs_dir)
    ir_plot = plot_info_ratio_by_tier(result.tier_summary, figs_dir)
    cal_plot = plot_calibration(result.calibration_curve, figs_dir)

    lines: list[str] = []
    lines.append(f"# {title}")
    lines.append("")
    lines.append(f"Generated: {generated_at}")
    lines.append(f"Evaluation horizon: {horizon_days} days")
    lines.append(f"Sources: {', '.join(sources) if sources else 'n/a'}")
    lines.append("")

    if result.tier_summary.empty:
        lines.append("No evaluated predictions yet.")
        output_path.mkdir(parents=True, exist_ok=True)
        report_path = output_path / "report.md"
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return report_path

    lines.append("## Tier Summary")
    lines.append("")
    summary = result.tier_summary.copy()
    summary["hit_rate"] = summary["hit_rate"].apply(_format_pct)
    summary["avg_return"] = summary["avg_return"].apply(_format_pct)
    lines.append(summary.to_markdown(index=False))
    lines.append("")

    lines.append("## Anonymized Leaderboard")
    lines.append("")
    leaderboard = result.creator_metrics.copy()
    leaderboard = leaderboard.sort_values("score", ascending=False)
    leaderboard = leaderboard[["anonymized_id", "tier", "predictions", "hit_rate", "info_ratio", "brier", "score"]]
    leaderboard["hit_rate"] = leaderboard["hit_rate"].apply(_format_pct)
    leaderboard["score"] = leaderboard["score"].round(3)
    leaderboard["info_ratio"] = leaderboard["info_ratio"].round(3)
    leaderboard["brier"] = leaderboard["brier"].round(3)
    lines.append(leaderboard.to_markdown(index=False))
    lines.append("")

    if hit_plot:
        lines.append("## Plots")
        lines.append("")
        rel = Path(hit_plot).relative_to(output_path)
        lines.append(f"![Hit rate by tier]({rel.as_posix()})")
    if ir_plot:
        rel = Path(ir_plot).relative_to(output_path)
        lines.append(f"![Information ratio by tier]({rel.as_posix()})")
    if cal_plot:
        rel = Path(cal_plot).relative_to(output_path)
        lines.append(f"![Calibration curve]({rel.as_posix()})")

    report_path = output_path / "report.md"
    output_path.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
