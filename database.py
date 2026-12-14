"""SQLite persistence for uploads and predictions."""
import os
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone


def _path():
    return os.environ.get("FRAUD_DB", "fraud.db")


@contextmanager
def get_conn():
    """Open a connection, commit on success, and ALWAYS close it (needed on Windows)."""
    conn = sqlite3.connect(_path())
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db():
    with get_conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS uploads (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT, total_rows INTEGER, fraud_count INTEGER, created_at TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            upload_id INTEGER REFERENCES uploads(id),
            source TEXT, amount REAL, fraud_probability REAL,
            prediction TEXT, threshold REAL, features TEXT, created_at TEXT)""")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_prediction(source, amount, prob, label, threshold, features, upload_id=None):
    with get_conn() as c:
        cur = c.execute(
            """INSERT INTO predictions
            (upload_id, source, amount, fraud_probability, prediction, threshold, features, created_at)
            VALUES (?,?,?,?,?,?,?,?)""",
            (upload_id, source, amount, prob, label, threshold, json.dumps(features), _now()))
        return cur.lastrowid


def save_upload(filename, total_rows, fraud_count):
    with get_conn() as c:
        cur = c.execute(
            "INSERT INTO uploads (filename, total_rows, fraud_count, created_at) VALUES (?,?,?,?)",
            (filename, total_rows, fraud_count, _now()))
        return cur.lastrowid


def recent_predictions(limit=20):
    with get_conn() as c:
        rows = c.execute(
            """SELECT id, source, amount, fraud_probability, prediction, threshold, created_at
               FROM predictions ORDER BY id DESC LIMIT ?""", (limit,)).fetchall()
    return [dict(r) for r in rows]
