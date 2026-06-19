# работа с sqlite
import sqlite3
from contextlib import contextmanager

import pandas as pd

import config


@contextmanager
def db_conn():
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with db_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS reviews (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                text       TEXT    NOT NULL,
                rating     INTEGER NOT NULL,
                product    TEXT    NOT NULL,
                date       TEXT    NOT NULL,
                user_id    TEXT    NOT NULL,
                user_name  TEXT,
                phone      TEXT,
                sentiment  INTEGER
            );

            CREATE TABLE IF NOT EXISTS users (
                user_id    TEXT PRIMARY KEY,
                user_name  TEXT,
                created_at TEXT DEFAULT (datetime('now'))
            );

            CREATE INDEX IF NOT EXISTS idx_reviews_product ON reviews(product);
            CREATE INDEX IF NOT EXISTS idx_reviews_user ON reviews(user_id);
            """
        )


def insert_many(df):
    cols = ["text", "rating", "product", "date", "user_id", "user_name", "phone", "sentiment"]
    records = df[cols].where(pd.notna(df[cols]), None)
    with db_conn() as conn:
        conn.executemany(
            f"INSERT INTO reviews ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            records.itertuples(index=False, name=None),
        )


def add_review(text, rating, product, user_id, user_name=None, phone=None, sentiment=None, date=None):
    from datetime import datetime

    date = date or datetime.now().strftime("%Y-%m-%d")
    with db_conn() as conn:
        cur = conn.execute(
            """INSERT INTO reviews (text, rating, product, date, user_id, user_name, phone, sentiment)
               VALUES (?,?,?,?,?,?,?,?)""",
            (text, rating, product, date, user_id, user_name, phone, sentiment),
        )
        return cur.lastrowid


def add_user(user_id, user_name=None):
    with db_conn() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO users (user_id, user_name) VALUES (?, ?)",
            (user_id, user_name),
        )


def load_reviews():
    with db_conn() as conn:
        df = pd.read_sql_query("SELECT * FROM reviews", conn)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def count_reviews():
    with db_conn() as conn:
        return conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]


def get_products():
    with db_conn() as conn:
        rows = conn.execute("SELECT DISTINCT product FROM reviews ORDER BY product").fetchall()
    return [r[0] for r in rows]


def get_user_reviews(user_id):
    with db_conn() as conn:
        df = pd.read_sql_query(
            "SELECT * FROM reviews WHERE user_id = ?", conn, params=(str(user_id),)
        )
    return df
