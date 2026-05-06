from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from .utils import utc_now_iso


def get_connection(db_path: str) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS creators (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT NOT NULL,
            handle TEXT NOT NULL,
            anonymized_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(source, handle)
        );

        CREATE TABLE IF NOT EXISTS posts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT NOT NULL,
            post_id TEXT NOT NULL,
            creator_id INTEGER NOT NULL,
            url TEXT,
            created_at TEXT NOT NULL,
            text TEXT NOT NULL,
            raw_json TEXT,
            UNIQUE(source, post_id),
            FOREIGN KEY(creator_id) REFERENCES creators(id)
        );

        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            post_id INTEGER NOT NULL,
            creator_id INTEGER NOT NULL,
            source TEXT NOT NULL,
            symbol TEXT NOT NULL,
            direction TEXT NOT NULL,
            confidence REAL,
            horizon_days INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            eval_date TEXT NOT NULL,
            price_at_t0 REAL,
            price_at_eval REAL,
            return REAL,
            hit INTEGER,
            benchmark_return REAL,
            excess_return REAL,
            evaluated_at TEXT,
            UNIQUE(post_id, symbol, direction, eval_date),
            FOREIGN KEY(post_id) REFERENCES posts(id),
            FOREIGN KEY(creator_id) REFERENCES creators(id)
        );
        """
    )
    conn.commit()


def upsert_creator(conn: sqlite3.Connection, source: str, handle: str, anonymized_id: str) -> int:
    conn.execute(
        """
        INSERT OR IGNORE INTO creators (source, handle, anonymized_id, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (source, handle, anonymized_id, utc_now_iso()),
    )
    row = conn.execute(
        "SELECT id FROM creators WHERE source = ? AND handle = ?",
        (source, handle),
    ).fetchone()
    conn.commit()
    return int(row["id"])


def insert_post(
    conn: sqlite3.Connection,
    source: str,
    post_id: str,
    creator_id: int,
    url: str,
    created_at: str,
    text: str,
    raw: dict | None,
) -> int | None:
    conn.execute(
        """
        INSERT OR IGNORE INTO posts (source, post_id, creator_id, url, created_at, text, raw_json)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (source, post_id, creator_id, url, created_at, text, json.dumps(raw) if raw else None),
    )
    row = conn.execute(
        "SELECT id FROM posts WHERE source = ? AND post_id = ?",
        (source, post_id),
    ).fetchone()
    conn.commit()
    return int(row["id"]) if row else None


def insert_prediction(
    conn: sqlite3.Connection,
    post_id: int,
    creator_id: int,
    source: str,
    symbol: str,
    direction: str,
    confidence: float | None,
    horizon_days: int,
    created_at: str,
    eval_date: str,
) -> None:
    conn.execute(
        """
        INSERT OR IGNORE INTO predictions (
            post_id, creator_id, source, symbol, direction, confidence,
            horizon_days, created_at, eval_date
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            post_id,
            creator_id,
            source,
            symbol,
            direction,
            confidence,
            horizon_days,
            created_at,
            eval_date,
        ),
    )
    conn.commit()


def fetch_pending_predictions(
    conn: sqlite3.Connection,
    as_of_date: str,
    limit: int = 1000,
) -> list[sqlite3.Row]:
    rows = conn.execute(
        """
        SELECT p.*
        FROM predictions p
        WHERE p.evaluated_at IS NULL
          AND date(p.eval_date) <= date(?)
        ORDER BY date(p.eval_date) ASC
        LIMIT ?
        """,
        (as_of_date, limit),
    ).fetchall()
    return rows


def update_prediction_evaluation(
    conn: sqlite3.Connection,
    prediction_id: int,
    price_at_t0: float,
    price_at_eval: float,
    actual_return: float,
    hit: int,
    benchmark_return: float,
    excess_return: float,
) -> None:
    conn.execute(
        """
        UPDATE predictions
        SET price_at_t0 = ?,
            price_at_eval = ?,
            return = ?,
            hit = ?,
            benchmark_return = ?,
            excess_return = ?,
            evaluated_at = ?
        WHERE id = ?
        """,
        (
            price_at_t0,
            price_at_eval,
            actual_return,
            hit,
            benchmark_return,
            excess_return,
            utc_now_iso(),
            prediction_id,
        ),
    )
    conn.commit()


def fetch_predictions_df(conn: sqlite3.Connection) -> pd.DataFrame:
    query = """
        SELECT
            p.id,
            p.creator_id,
            c.anonymized_id,
            c.source as creator_source,
            c.handle as creator_handle,
            p.source,
            p.symbol,
            p.direction,
            p.confidence,
            p.horizon_days,
            p.created_at,
            p.eval_date,
            p.price_at_t0,
            p.price_at_eval,
            p.return,
            p.hit,
            p.benchmark_return,
            p.excess_return,
            p.evaluated_at
        FROM predictions p
        JOIN creators c ON c.id = p.creator_id
    """
    return pd.read_sql_query(query, conn)
