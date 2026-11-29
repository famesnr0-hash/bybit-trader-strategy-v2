#!/usr/bin/env python3
"""Trading Journal & Database Logger (PostgreSQL + SQLite fallback).

Records every trade execution, result, and hourly equity snapshot into:
1. PostgreSQL (when DATABASE_URL is configured, e.g. on Render) or SQLite (data/journal.db)
2. CSV Export file (data/trading_journal.csv) for one-click download
"""

import os
import sqlite3
import json
import csv
from datetime import datetime, timezone
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

try:
    import psycopg2
    import psycopg2.extras
except ImportError:
    psycopg2 = None

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "journal.db")
CSV_PATH = os.path.join(os.path.dirname(__file__), "data", "trading_journal.csv")
AI_PREDICTIONS_CSV_PATH = os.path.join(os.path.dirname(__file__), "data", "ai_advisor_predictions.csv")


def _get_database_url() -> str:
    return os.getenv("DATABASE_URL", "").strip()


def _is_postgres() -> bool:
    url = _get_database_url()
    return bool(url and url.startswith("postgres") and psycopg2 is not None)


def _get_connection():
    """Returns a database connection (PostgreSQL or SQLite)."""
    if _is_postgres():
        return psycopg2.connect(_get_database_url())
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    return sqlite3.connect(DB_PATH)


def _ph() -> str:
    """Returns SQL parameter placeholder for active backend."""
    return "%s" if _is_postgres() else "?"


def init_journal_db():
    """Initializes the database schema if not present."""
    conn = _get_connection()
    cursor = conn.cursor()
    id_col = "SERIAL PRIMARY KEY" if _is_postgres() else "INTEGER PRIMARY KEY AUTOINCREMENT"

    cursor.execute(f"""
        CREATE TABLE IF NOT EXISTS trades (
            id {id_col},
            timestamp TEXT NOT NULL,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            entry_price DOUBLE PRECISION NOT NULL,
            exit_price DOUBLE PRECISION,
            stop_loss DOUBLE PRECISION NOT NULL,
            take_profit DOUBLE PRECISION NOT NULL,
            qty DOUBLE PRECISION NOT NULL,
            pnl_dollar DOUBLE PRECISION DEFAULT 0.0,
            pnl_r DOUBLE PRECISION DEFAULT 0.0,
            status TEXT NOT NULL,
            reason TEXT,
            balance_after DOUBLE PRECISION
        )
    """)
    cursor.execute(f"""
        CREATE TABLE IF NOT EXISTS hourly_snapshots (
            id {id_col},
            timestamp TEXT NOT NULL,
            wallet_balance DOUBLE PRECISION NOT NULL,
            daily_drawdown_pct DOUBLE PRECISION NOT NULL,
            open_positions_count INTEGER NOT NULL,
            notes TEXT
        )
    """)
    cursor.execute(f"""
        CREATE TABLE IF NOT EXISTS ai_advisor_predictions (
            id {id_col},
            timestamp TEXT NOT NULL,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            entry_price DOUBLE PRECISION NOT NULL,
            current_price DOUBLE PRECISION NOT NULL,
            cur_r DOUBLE PRECISION NOT NULL,
            action_id INTEGER NOT NULL,
            action_name TEXT NOT NULL,
            action_short TEXT NOT NULL,
            confidence DOUBLE PRECISION NOT NULL,
            rationale TEXT,
            inference_mode TEXT NOT NULL,
            features_json TEXT
        )
    """)
    conn.commit()
    conn.close()


def log_trade(
    symbol: str,
    side: str,
    entry_price: float,
    sl: float,
    tp: float,
    qty: float,
    reason: str = "",
    balance: float = 0.0,
    status: str = "OPEN",
) -> int:
    """Logs a new trade or order."""
    init_journal_db()
    conn = _get_connection()
    cursor = conn.cursor()
    p = _ph()
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    if _is_postgres():
        cursor.execute(
            f"""
            INSERT INTO trades (timestamp, symbol, side, entry_price, stop_loss, take_profit, qty, status, reason, balance_after)
            VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})
            RETURNING id
            """,
            (now_str, symbol.upper(), side.upper(), float(entry_price), float(sl), float(tp), float(qty), status, reason, float(balance)),
        )
        trade_id = cursor.fetchone()[0]
    else:
        cursor.execute(
            f"""
            INSERT INTO trades (timestamp, symbol, side, entry_price, stop_loss, take_profit, qty, status, reason, balance_after)
            VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})
            """,
            (now_str, symbol.upper(), side.upper(), float(entry_price), float(sl), float(tp), float(qty), status, reason, float(balance)),
        )
        trade_id = cursor.lastrowid

    conn.commit()
    conn.close()
    export_to_csv()
    return trade_id


def close_trade(trade_id: int, exit_price: float, pnl_dollar: float, pnl_r: float, balance_after: float):
    """Closes an active trade in the journal."""
    init_journal_db()
    conn = _get_connection()
    cursor = conn.cursor()
    p = _ph()
    cursor.execute(
        f"""
        UPDATE trades
        SET exit_price = {p}, pnl_dollar = {p}, pnl_r = {p}, status = 'CLOSED', balance_after = {p}
        WHERE id = {p}
        """,
        (float(exit_price), float(pnl_dollar), float(pnl_r), float(balance_after), trade_id),
    )
    conn.commit()
    conn.close()
    export_to_csv()


def log_hourly_snapshot(balance: float, drawdown_pct: float, open_count: int, notes: str = ""):
    """Logs hourly snapshot."""
    init_journal_db()
    conn = _get_connection()
    cursor = conn.cursor()
    p = _ph()
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    cursor.execute(
        f"""
        INSERT INTO hourly_snapshots (timestamp, wallet_balance, daily_drawdown_pct, open_positions_count, notes)
        VALUES ({p}, {p}, {p}, {p}, {p})
        """,
        (now_str, float(balance), float(drawdown_pct), int(open_count), notes),
    )
    conn.commit()
    conn.close()


def export_to_csv() -> str:
    """Exports trades table to CSV."""
    init_journal_db()
    conn = _get_connection()
    df = pd.read_sql_query("SELECT * FROM trades ORDER BY id DESC", conn)
    conn.close()
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    df.to_csv(CSV_PATH, index=False)
    return CSV_PATH


def get_recent_trades(limit: int = 50) -> list:
    """Returns recent trades as list of dicts."""
    init_journal_db()
    conn = _get_connection()
    p = _ph()
    if _is_postgres():
        cursor = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cursor.execute(f"SELECT * FROM trades ORDER BY id DESC LIMIT {p}", (limit,))
        rows = [dict(r) for r in cursor.fetchall()]
    else:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute(f"SELECT * FROM trades ORDER BY id DESC LIMIT {p}", (limit,))
        rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def get_latest_snapshot() -> dict:
    """Returns the latest hourly snapshot if available."""
    init_journal_db()
    conn = _get_connection()
    if _is_postgres():
        cursor = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cursor.execute("SELECT * FROM hourly_snapshots ORDER BY id DESC LIMIT 1")
        row = cursor.fetchone()
    else:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM hourly_snapshots ORDER BY id DESC LIMIT 1")
        row = cursor.fetchone()
    conn.close()
    return dict(row) if row else {}


def log_ai_prediction(pred: dict):
    """Persists an AI Advisor prediction to SQLite/PostgreSQL and appends to CSV."""
    try:
        init_journal_db()
        conn = _get_connection()
        cursor = conn.cursor()
        p = _ph()
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        
        symbol = str(pred.get("symbol", ""))
        side = str(pred.get("side", ""))
        entry_price = float(pred.get("entry_price", 0.0))
        current_price = float(pred.get("current_price", 0.0))
        cur_r = float(pred.get("cur_r", 0.0))
        action_id = int(pred.get("action_id", 0))
        action_name = str(pred.get("action_name", ""))
        action_short = str(pred.get("action_short", ""))
        confidence = float(pred.get("confidence", 0.0))
        rationale = str(pred.get("rationale", ""))
        inference_mode = str(pred.get("inference_mode", "heuristic_fallback"))
        features_json = json.dumps(pred.get("features", {})) if "features" in pred else ""

        cursor.execute(
            f"""
            INSERT INTO ai_advisor_predictions (
                timestamp, symbol, side, entry_price, current_price,
                cur_r, action_id, action_name, action_short, confidence,
                rationale, inference_mode, features_json
            ) VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})
            """,
            (
                now_str, symbol, side, entry_price, current_price,
                cur_r, action_id, action_name, action_short, confidence,
                rationale, inference_mode, features_json
            )
        )
        conn.commit()
        conn.close()

        # Append to durable CSV
        os.makedirs(os.path.dirname(AI_PREDICTIONS_CSV_PATH), exist_ok=True)
        file_exists = os.path.exists(AI_PREDICTIONS_CSV_PATH)
        with open(AI_PREDICTIONS_CSV_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    "Timestamp_UTC", "Symbol", "Side", "Entry_Price", "Current_Price",
                    "Cur_R", "Action_ID", "Action_Name", "Action_Short", "Confidence_Pct",
                    "Rationale", "Inference_Mode"
                ])
            writer.writerow([
                now_str, symbol, side, f"{entry_price:.4f}", f"{current_price:.4f}",
                f"{cur_r:.2f}", action_id, action_name, action_short, f"{confidence:.1f}",
                rationale, inference_mode
            ])
    except Exception as e:
        # Non-blocking failure guarantee
        print(f"[!] Warning: Failed to log AI prediction: {e}")


def get_recent_ai_predictions(limit: int = 50) -> list:
    """Returns recent AI predictions from database."""
    init_journal_db()
    conn = _get_connection()
    p = _ph()
    if _is_postgres():
        cursor = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cursor.execute(f"SELECT * FROM ai_advisor_predictions ORDER BY id DESC LIMIT {p}", (limit,))
        rows = [dict(r) for r in cursor.fetchall()]
    else:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute(f"SELECT * FROM ai_advisor_predictions ORDER BY id DESC LIMIT {p}", (limit,))
        rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


if __name__ == "__main__":
    init_journal_db()
    backend = "PostgreSQL" if _is_postgres() else f"SQLite ({DB_PATH})"
    print("Journal database initialized using:", backend)
