# Fake Guru Accuracy Audit

Quant-style audit of public finance predictions with timestamped capture, hit rate, calibration, and risk-adjusted scoring in anonymized tiers.

## What it does
- Ingest public posts from X (via Nitter RSS) and Reddit JSON endpoints
- Extract ticker-direction predictions from text (directional signals)
- Evaluate outcomes after a fixed horizon (default 30 days)
- Score creators on hit rate, calibration, and information ratio
- Publish anonymized tiers and a report with plots

## Quick start
1) Create a virtual environment and install deps

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2) Initialize config and database

```
python -m guru_audit.cli init
```

3) Edit config.yaml
- Add X and Reddit handles you want to track
- Change anonymization_salt to any private string

4) Run the pipeline

```
python -m guru_audit.cli pipeline
```

5) Open the report
- reports/latest/report.md

## Notes on data collection
- Uses only public pages and RSS feeds
- Respect platform terms and robots.txt
- Add your own API keys and authenticated sources if needed

## Backtest mode
- Set `backtest_min_age_days` to ensure only older posts are ingested.
- For Reddit, use `listing: top` with `time_filter: year` (or `all`) to pull older posts.
- For higher volume, set `listings` and increase `max_pages` and `limit`.
- Increase `reddit.limit` and `reddit.max_pages` to ingest more posts per subreddit/user.
- If you see 429 errors, increase `reddit.request_delay_sec` or reduce `max_pages`.

## Metrics (short)
- Hit rate: fraction of correct direction calls
- Calibration: Brier score and reliability curve when confidence is present
- Risk-adjusted: information ratio on per-prediction excess returns vs SPY

## Price data
- Stooq is the default source for equities.
- Yahoo Finance is supported via `yfinance` for broader coverage.
- Set `price_source.provider` to `yahoo`, or use `fallback_provider: yahoo`.
- For crypto tickers, Yahoo often uses `BTC-USD` style symbols.
- CoinGecko is supported as `crypto_provider: coingecko` and used as a last fallback.
- You can add `crypto_symbol_overrides` for ambiguous tickers (e.g., `SPX`, `TOKEN`).
- A starter override map for common crypto tickers is included in the default config.

## CSV fallback
You can import a CSV if scraping is limited:

```
python -m guru_audit.cli import-csv data/sample_predictions.csv
```

CSV columns:
- source, handle, created_at, text, symbol, direction, confidence, horizon_days

## Portfolio GIF
Generate a GIF comparing the recommendation portfolio to a Monte Carlo baseline:

```
python -m guru_audit.cli portfolio-gif
```

Optional args:
- `--mc-paths` (default 100)
- `--seed` (default 42)
- `--max-trades` (default 500)
- `--max-frames` (default 200)

## Disclaimer
This is a research-style audit tool and not financial advice.
