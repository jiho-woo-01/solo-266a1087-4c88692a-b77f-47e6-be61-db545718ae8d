"""SQLite storage layer for the sampler service.

The database file path is read from the ``DB_PATH`` environment variable at
connection time, so tests and operators can relocate it without touching code.
"""

from __future__ import annotations

import json
import os
import sqlite3

DEFAULT_DB_PATH = "sampler.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS rounds (
    round_id      TEXT PRIMARY KEY,
    batch_size    INTEGER NOT NULL,          -- initial per-rank batch size
    total_samples INTEGER NOT NULL,
    created_at    TEXT NOT NULL
);

-- Ordered, non-repeating sample ids. idx is the global position in the round.
CREATE TABLE IF NOT EXISTS samples (
    round_id    TEXT NOT NULL,
    idx         INTEGER NOT NULL,
    sample_json TEXT NOT NULL,               -- JSON-encoded sample id (type-preserving)
    PRIMARY KEY (round_id, idx)
);
CREATE UNIQUE INDEX IF NOT EXISTS samples_unique
    ON samples (round_id, sample_json);

-- One row per rank-list ("group") registration. A group change appends a new
-- generation whose base_offset is the number of samples already consumed, so
-- regrouping is O(1) in the number of remaining samples.
CREATE TABLE IF NOT EXISTS generations (
    round_id        TEXT NOT NULL,
    seq             INTEGER NOT NULL,        -- 0, 1, 2, ... increases per regroup
    base_offset     INTEGER NOT NULL,        -- samples consumed before this generation
    batch_size      INTEGER NOT NULL,        -- per-rank batch size for this generation
    ranks_json      TEXT NOT NULL,           -- JSON array of ranks, in assignment order
    step_size       INTEGER NOT NULL,        -- batch_size * len(ranks)
    completed_steps INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL,
    PRIMARY KEY (round_id, seq)
);

-- Persisted per-(generation, step, rank) confirmations. Survives restarts;
-- rows from superseded generations are simply never consulted again.
CREATE TABLE IF NOT EXISTS confirmations (
    round_id   TEXT NOT NULL,
    gen_seq    INTEGER NOT NULL,
    step       INTEGER NOT NULL,
    rank_json  TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (round_id, gen_seq, step, rank_json)
);

-- Every rank that has ever belonged to a group of the round, mapped to the
-- first generation in which it appeared. This makes "did this rank serve in
-- any earlier group of this round?" an O(1) indexed lookup, so request
-- validation never scans the historical group rosters. It also covers rows
-- backfilled from a pre-upgrade database volume (see backfill_rank_history).
CREATE TABLE IF NOT EXISTS rank_history (
    round_id   TEXT NOT NULL,
    rank_json  TEXT NOT NULL,               -- canonical JSON-encoded rank
    first_seq  INTEGER NOT NULL,             -- generation in which it first appeared
    PRIMARY KEY (round_id, rank_json)
) WITHOUT ROWID;
"""


def db_path() -> str:
    return os.environ.get("DB_PATH", DEFAULT_DB_PATH)


def connect() -> sqlite3.Connection:
    """Open a connection in autocommit mode; callers manage transactions."""
    path = db_path()
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def backfill_rank_history(conn: sqlite3.Connection) -> None:
    """Populate ``rank_history`` from generations written before the upgrade.

    Runs once at startup on databases that predate the table. Each historical
    roster is walked in (round, seq) order; ``INSERT OR IGNORE`` keeps the
    lowest seq (the generation in which a rank first appeared). This is a
    one-time migration over already-committed rosters, not part of any request
    path — fetch/regroup never scan old rosters.
    """
    rows = conn.execute(
        "SELECT round_id, seq, ranks_json FROM generations"
        " ORDER BY round_id, seq"
    ).fetchall()
    payload = []
    for row in rows:
        for rank in json.loads(row["ranks_json"]):
            payload.append(
                (row["round_id"], json.dumps(rank, ensure_ascii=False, sort_keys=True), row["seq"])
            )
    if payload:
        conn.executemany(
            "INSERT OR IGNORE INTO rank_history (round_id, rank_json, first_seq)"
            " VALUES (?, ?, ?)",
            payload,
        )


def init_db() -> None:
    conn = connect()
    try:
        conn.executescript(SCHEMA)
        # Pre-upgrade volumes already contain generations but no rank_history.
        # Backfill only when the index is empty (fresh databases have nothing
        # to migrate, and upgraded databases only pay this cost once).
        if conn.execute("SELECT 1 FROM rank_history LIMIT 1").fetchone() is None:
            backfill_rank_history(conn)
    finally:
        conn.close()
