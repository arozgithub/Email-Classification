"""
database.py
-----------
Handles persistence of classified email records using SQLite (primary store)
and CSV export (secondary store).

Schema
------
Table: emails
  email_id       TEXT PRIMARY KEY
  filename       TEXT
  folder         TEXT
  subject        TEXT
  body           TEXT
  sender         TEXT
  date           TEXT   (ISO-8601 string, nullable)
  classification TEXT
  reasoning      TEXT
  confidence     REAL
  processed_at   TEXT   (ISO-8601 UTC timestamp)
"""

import csv
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import pandas as pd

from email_loader import EmailRecord

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DB_FILENAME  = "email_results.db"
CSV_FILENAME = "results.csv"

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS emails (
    email_id       TEXT PRIMARY KEY,
    filename       TEXT,
    folder         TEXT,
    subject        TEXT,
    body           TEXT,
    sender         TEXT,
    date           TEXT,
    classification TEXT,
    reasoning      TEXT,
    confidence     REAL DEFAULT 0.0,
    processed_at   TEXT
);
"""

COLUMN_ORDER = [
    "email_id", "filename", "folder", "subject", "body",
    "sender", "date", "classification", "reasoning", "confidence", "processed_at",
]


# ---------------------------------------------------------------------------
# Connection helpers
# ---------------------------------------------------------------------------

def get_connection(db_path: str) -> sqlite3.Connection:
    """Return a SQLite connection with WAL mode enabled for concurrency."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.row_factory = sqlite3.Row
    return conn


def initialise_db(db_path: str) -> None:
    """Create the emails table if it does not already exist."""
    with get_connection(db_path) as conn:
        conn.execute(CREATE_TABLE_SQL)
        conn.commit()
    logger.info("Database initialised at: %s", db_path)


# ---------------------------------------------------------------------------
# Write operations
# ---------------------------------------------------------------------------

def _record_to_row(record: EmailRecord, processed_at: str) -> tuple:
    """Convert an EmailRecord to a tuple matching COLUMN_ORDER."""
    date_str = (
        record.date.isoformat()
        if isinstance(record.date, datetime)
        else str(record.date) if record.date else None
    )
    return (
        record.email_id,
        record.filename,
        record.folder,
        record.subject,
        record.body,
        record.sender,
        date_str,
        record.classification,
        record.reasoning,
        record.confidence,
        processed_at,
    )


def save_records(records: List[EmailRecord], db_path: str) -> None:
    """
    Upsert a list of classified EmailRecord objects into the SQLite database.
    Uses INSERT OR REPLACE to handle re-classifications.

    Parameters
    ----------
    records  : List of fully classified EmailRecord objects.
    db_path  : Path to the SQLite database file.
    """
    if not records:
        logger.warning("save_records called with empty list – nothing to save.")
        return

    processed_at = datetime.now(timezone.utc).isoformat()
    rows = [_record_to_row(r, processed_at) for r in records]

    placeholders = ", ".join("?" * len(COLUMN_ORDER))
    upsert_sql = (
        f"INSERT OR REPLACE INTO emails ({', '.join(COLUMN_ORDER)}) "
        f"VALUES ({placeholders})"
    )

    with get_connection(db_path) as conn:
        conn.executemany(upsert_sql, rows)
        conn.commit()

    logger.info("Saved %d records to database '%s'", len(records), db_path)


def update_classification(
    email_id: str,
    classification: str,
    reasoning: str,
    confidence: float,
    db_path: str,
) -> None:
    """
    Update the classification of a single email (used by the reclassify feature).
    """
    processed_at = datetime.now(timezone.utc).isoformat()
    sql = """
        UPDATE emails
        SET classification = ?,
            reasoning      = ?,
            confidence     = ?,
            processed_at   = ?
        WHERE email_id = ?
    """
    with get_connection(db_path) as conn:
        conn.execute(sql, (classification, reasoning, confidence, processed_at, email_id))
        conn.commit()
    logger.info("Updated classification for email_id=%s → %s", email_id, classification)


# ---------------------------------------------------------------------------
# Read operations
# ---------------------------------------------------------------------------

def load_all_as_dataframe(db_path: str) -> pd.DataFrame:
    """
    Load the entire emails table into a pandas DataFrame.

    Returns an empty DataFrame with the correct columns if the DB is empty.
    """
    if not Path(db_path).exists():
        logger.warning("Database not found at '%s'. Returning empty DataFrame.", db_path)
        return pd.DataFrame(columns=COLUMN_ORDER)

    with get_connection(db_path) as conn:
        df = pd.read_sql_query("SELECT * FROM emails ORDER BY date DESC", conn)

    # Parse date column
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)

    logger.info("Loaded %d rows from database '%s'", len(df), db_path)
    return df


def get_record_by_id(email_id: str, db_path: str) -> Optional[dict]:
    """Return a single email record as a dict, or None if not found."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM emails WHERE email_id = ?", (email_id,)
        ).fetchone()
    return dict(row) if row else None


def get_summary_stats(db_path: str) -> dict:
    """
    Return a summary dict with total count and per-category counts.
    """
    df = load_all_as_dataframe(db_path)
    if df.empty:
        return {}
    stats = {"Total Emails": len(df)}
    counts = df["classification"].value_counts().to_dict()
    stats.update(counts)
    return stats


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export_to_csv(db_path: str, csv_path: str) -> None:
    """Export the full emails table to a CSV file."""
    df = load_all_as_dataframe(db_path)
    if df.empty:
        logger.warning("No data to export.")
        return
    df.to_csv(csv_path, index=False, quoting=csv.QUOTE_ALL)
    logger.info("Exported %d rows to '%s'", len(df), csv_path)
