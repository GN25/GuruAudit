from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import typer
from rich import print
from rich.progress import track

from .config import load_config, write_default_config
from .db import (
    fetch_pending_predictions,
    fetch_predictions_df,
    get_connection,
    init_db,
    insert_post,
    insert_prediction,
    update_prediction_evaluation,
    upsert_creator,
)
from .ingest.extract import extract_predictions
from .ingest.reddit import paginate_subreddit_listing, paginate_user_submissions, parse_submission
from .ingest.x_nitter import fetch_handle_rss
from .prices import PriceStore, parse_date
from .report import render_report
from .scoring import compute_metrics
from .utils import stable_hash_id
from .portfolio_gif import render_portfolio_gif

app = typer.Typer(add_completion=False)


@app.command()
def init(config_path: str = "config.yaml", force: bool = False) -> None:
    """Create default config and database."""
    if not Path(config_path).exists() or force:
        write_default_config(config_path)
        print(f"Wrote default config to {config_path}")
    config = load_config(config_path)
    conn = get_connection(config["database_path"])
    init_db(conn)
    print("Database ready")


@app.command()
def ingest(config_path: str = "config.yaml") -> None:
    """Ingest public posts and extract predictions."""
    config = load_config(config_path)
    conn = get_connection(config["database_path"])
    init_db(conn)

    default_horizon_days = int(config.get("default_horizon_days", 30))
    salt = config.get("anonymization_salt", "change-me")
    min_age_days = int(config.get("backtest_min_age_days", default_horizon_days))
    cutoff = datetime.now(timezone.utc) - timedelta(days=min_age_days)

    sources = config.get("sources", {})
    ingested = 0
    predictions = 0

    x_cfg = sources.get("x", {})
    if x_cfg.get("enabled", False):
        nitter_base = x_cfg.get("nitter_base", "https://nitter.net")
        for handle in x_cfg.get("handles", []):
            anon = stable_hash_id("x", handle, salt)
            creator_id = upsert_creator(conn, "x", handle, anon)
            posts = fetch_handle_rss(handle, nitter_base)
            for post in posts:
                created_at = post["created_at"].astimezone(timezone.utc)
                if created_at > cutoff:
                    continue
                created_iso = created_at.strftime("%Y-%m-%dT%H:%M:%SZ")
                post_id = insert_post(
                    conn,
                    "x",
                    str(post["post_id"]),
                    creator_id,
                    post.get("url", ""),
                    created_iso,
                    post.get("text", ""),
                    post.get("raw"),
                )
                if not post_id:
                    continue
                ingested += 1
                candidates = extract_predictions(post.get("text", ""), created_at, default_horizon_days)
                for cand in candidates:
                    insert_prediction(
                        conn,
                        post_id,
                        creator_id,
                        "x",
                        cand.symbol,
                        cand.direction,
                        cand.confidence,
                        cand.horizon_days,
                        cand.created_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        cand.eval_date.strftime("%Y-%m-%d"),
                    )
                    predictions += 1

    reddit_cfg = sources.get("reddit", {})
    if reddit_cfg.get("enabled", False):
        user_agent = reddit_cfg.get("user_agent", "GuruAuditBot/0.1")
        listing = reddit_cfg.get("listing", "new")
        time_filter = reddit_cfg.get("time_filter")
        limit = int(reddit_cfg.get("limit", 50))
        listings = reddit_cfg.get("listings")
        if isinstance(listings, str):
            listings = [listings]
        if not listings:
            listings = [listing] if listing else ["new"]
        listings = [str(item) for item in listings]
        max_pages = int(reddit_cfg.get("max_pages", 1))
        request_delay_sec = float(reddit_cfg.get("request_delay_sec", 0.0))
        max_retries = int(reddit_cfg.get("max_retries", 3))
        for user in reddit_cfg.get("users", []):
            anon = stable_hash_id("reddit", user, salt)
            creator_id = upsert_creator(conn, "reddit", user, anon)
            posts = paginate_user_submissions(
                user,
                user_agent,
                limit=limit,
                max_pages=max_pages,
                request_delay_sec=request_delay_sec,
                max_retries=max_retries,
            )
            for raw in posts:
                parsed = parse_submission(raw)
                created_at = parsed["created_at"].astimezone(timezone.utc)
                if created_at > cutoff:
                    continue
                created_iso = created_at.strftime("%Y-%m-%dT%H:%M:%SZ")
                post_id = insert_post(
                    conn,
                    "reddit",
                    str(parsed["post_id"]),
                    creator_id,
                    parsed.get("url", ""),
                    created_iso,
                    parsed.get("text", ""),
                    parsed.get("raw"),
                )
                if not post_id:
                    continue
                ingested += 1
                candidates = extract_predictions(parsed.get("text", ""), created_at, default_horizon_days)
                for cand in candidates:
                    insert_prediction(
                        conn,
                        post_id,
                        creator_id,
                        "reddit",
                        cand.symbol,
                        cand.direction,
                        cand.confidence,
                        cand.horizon_days,
                        cand.created_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        cand.eval_date.strftime("%Y-%m-%d"),
                    )
                    predictions += 1

        for subreddit in reddit_cfg.get("subreddits", []):
            for listing_name in listings:
                posts = paginate_subreddit_listing(
                    subreddit,
                    user_agent,
                    listing=listing_name,
                    limit=limit,
                    time_filter=time_filter,
                    max_pages=max_pages,
                    request_delay_sec=request_delay_sec,
                    max_retries=max_retries,
                )
                for raw in posts:
                    parsed = parse_submission(raw)
                    author = parsed.get("author")
                    if not author:
                        continue
                    anon = stable_hash_id("reddit", author, salt)
                    creator_id = upsert_creator(conn, "reddit", author, anon)
                    created_at = parsed["created_at"].astimezone(timezone.utc)
                    if created_at > cutoff:
                        continue
                    created_iso = created_at.strftime("%Y-%m-%dT%H:%M:%SZ")
                    post_id = insert_post(
                        conn,
                        "reddit",
                        str(parsed["post_id"]),
                        creator_id,
                        parsed.get("url", ""),
                        created_iso,
                        parsed.get("text", ""),
                        parsed.get("raw"),
                    )
                    if not post_id:
                        continue
                    ingested += 1
                    candidates = extract_predictions(parsed.get("text", ""), created_at, default_horizon_days)
                    for cand in candidates:
                        insert_prediction(
                            conn,
                            post_id,
                            creator_id,
                            "reddit",
                            cand.symbol,
                            cand.direction,
                            cand.confidence,
                            cand.horizon_days,
                            cand.created_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            cand.eval_date.strftime("%Y-%m-%d"),
                        )
                        predictions += 1

    print(f"Ingested posts: {ingested}")
    print(f"Extracted predictions: {predictions}")


@app.command("import-csv")
def import_csv(csv_path: str, config_path: str = "config.yaml") -> None:
    """Import pre-parsed predictions from CSV."""
    import pandas as pd

    config = load_config(config_path)
    conn = get_connection(config["database_path"])
    init_db(conn)
    salt = config.get("anonymization_salt", "change-me")

    df = pd.read_csv(csv_path)
    for _, row in df.iterrows():
        source = str(row["source"])
        handle = str(row["handle"])
        created_at = datetime.fromisoformat(str(row["created_at"]).replace("Z", "+00:00"))
        anon = stable_hash_id(source, handle, salt)
        creator_id = upsert_creator(conn, source, handle, anon)
        post_id = insert_post(
            conn,
            source,
            f"csv-{row.name}",
            creator_id,
            "",
            created_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            str(row.get("text", "")),
            None,
        )
        if not post_id:
            continue
        insert_prediction(
            conn,
            post_id,
            creator_id,
            source,
            str(row["symbol"]),
            str(row["direction"]),
            float(row["confidence"]) if not pd.isna(row.get("confidence")) else None,
            int(row.get("horizon_days", config.get("default_horizon_days", 30))),
            created_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            (created_at + pd.Timedelta(days=int(row.get("horizon_days", 30)))).strftime("%Y-%m-%d"),
        )

    print(f"Imported {len(df)} rows")


@app.command()
def evaluate(config_path: str = "config.yaml", as_of: Optional[str] = None) -> None:
    """Evaluate pending predictions against price data."""
    config = load_config(config_path)
    conn = get_connection(config["database_path"])
    init_db(conn)

    as_of_date = parse_date(as_of).strftime("%Y-%m-%d")
    price_cfg = config.get("price_source", {})
    store = PriceStore(
        price_cfg.get("cache_dir", "data/prices"),
        price_cfg.get("provider", "stooq"),
        price_cfg.get("fallback_provider"),
        price_cfg.get("crypto_provider"),
        price_cfg.get("crypto_symbol_overrides"),
    )
    benchmark = config.get("benchmark_symbol", "SPY")

    pending = fetch_pending_predictions(conn, as_of_date)
    if not pending:
        print("No pending predictions")
        return

    for row in track(pending, description="Evaluating"):
        created_at = datetime.fromisoformat(row["created_at"].replace("Z", "+00:00"))
        eval_date = datetime.fromisoformat(row["eval_date"]).date()

        price_t0 = store.price_on_or_after(row["symbol"], created_at.date())
        price_eval = store.price_on_or_after(row["symbol"], eval_date)
        bench_t0 = store.price_on_or_after(benchmark, created_at.date())
        bench_eval = store.price_on_or_after(benchmark, eval_date)

        if not price_t0 or not price_eval or not bench_t0 or not bench_eval:
            continue
        if price_t0[0] <= 0 or bench_t0[0] <= 0:
            continue

        actual_return = (price_eval[0] - price_t0[0]) / price_t0[0]
        benchmark_return = (bench_eval[0] - bench_t0[0]) / bench_t0[0]
        direction = row["direction"]
        strategy_return = actual_return if direction == "up" else -actual_return
        hit = 1 if strategy_return > 0 else 0
        excess_return = strategy_return - benchmark_return

        update_prediction_evaluation(
            conn,
            int(row["id"]),
            price_t0[0],
            price_eval[0],
            actual_return,
            hit,
            benchmark_return,
            excess_return,
        )

    print("Evaluation complete")


@app.command()
def report(config_path: str = "config.yaml", output_dir: Optional[str] = None) -> None:
    """Generate Markdown report with plots."""
    config = load_config(config_path)
    conn = get_connection(config["database_path"])
    init_db(conn)

    predictions = fetch_predictions_df(conn)
    tier_quantiles = config.get("tier_quantiles", [0.2, 0.8])
    result = compute_metrics(predictions, tier_quantiles)

    report_cfg = config.get("report", {})
    output_dir = output_dir or report_cfg.get("output_dir", "reports/latest")
    title = report_cfg.get("title", "Fake Guru Accuracy Audit")

    sources = [k for k, v in config.get("sources", {}).items() if v.get("enabled", False)]

    path = render_report(
        result,
        title=title,
        output_dir=output_dir,
        sources=sources,
        horizon_days=int(config.get("default_horizon_days", 30)),
    )
    print(f"Report written to {path}")


@app.command("portfolio-gif")
def portfolio_gif(
    config_path: str = "config.yaml",
    output_path: Optional[str] = None,
    mc_paths: int = 100,
    seed: int = 42,
    max_trades: int = 500,
    max_frames: int = 200,
    mc_source: str = "auto",
) -> None:
    """Generate a GIF comparing recommendations vs Monte Carlo returns."""
    config = load_config(config_path)
    conn = get_connection(config["database_path"])
    init_db(conn)

    predictions = fetch_predictions_df(conn)
    if predictions.empty:
        print("No predictions available")
        return

    report_cfg = config.get("report", {})
    output_dir = report_cfg.get("output_dir", "reports/latest")
    output_path = output_path or str(Path(output_dir) / "portfolio_vs_mc.gif")

    price_cfg = config.get("price_source", {})
    store = PriceStore(
        price_cfg.get("cache_dir", "data/prices"),
        price_cfg.get("provider", "stooq"),
        price_cfg.get("fallback_provider"),
        price_cfg.get("crypto_provider"),
        price_cfg.get("crypto_symbol_overrides"),
    )

    horizon_days = int(config.get("default_horizon_days", 30))
    try:
        result = render_portfolio_gif(
            predictions,
            store,
            horizon_days=horizon_days,
            output_path=output_path,
            mc_paths=mc_paths,
            seed=seed,
            max_trades=max_trades,
            max_frames=max_frames,
            mc_source=mc_source,
        )
    except ValueError as exc:
        print(str(exc))
        return

    print(f"GIF written to {result.output_path}")


@app.command()
def pipeline(config_path: str = "config.yaml") -> None:
    """Run ingest, evaluate, and report."""
    ingest(config_path)
    evaluate(config_path)
    report(config_path)


if __name__ == "__main__":
    app()
