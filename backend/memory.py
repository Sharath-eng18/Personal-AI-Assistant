"""SQLite persistent memory store for Jarvis conversation history and user facts."""

from pathlib import Path
import sqlite3

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "jarvis.db"


def _connect() -> sqlite3.Connection:
    """Open a SQLite connection to data/jarvis.db, creating data/ if needed."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the messages and facts tables if they do not already exist."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS facts (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def save_message(role: str, content: str) -> None:
    """Persist a conversation message to the messages table."""
    with _connect() as conn:
        conn.execute(
            "INSERT INTO messages (role, content) VALUES (?, ?)",
            (role, content),
        )


def get_recent_messages(limit: int = 12) -> list[dict[str, str]]:
    """Return up to `limit` most recent messages in chronological order."""
    if limit <= 0:
        return []

    with _connect() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()

    return [
        {"role": row["role"], "content": row["content"]}
        for row in reversed(rows)
    ]


def clear_messages() -> None:
    """Delete all saved conversation messages without touching saved facts."""
    with _connect() as conn:
        conn.execute("DELETE FROM messages")


def save_fact(key: str, value: str) -> None:
    """Insert or update a permanent user fact normalized to a lowercase key."""
    normalized_key = key.strip().lower()
    if not normalized_key:
        raise ValueError("Fact key cannot be empty.")

    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO facts (key, value, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at = CURRENT_TIMESTAMP
            """,
            (normalized_key, value.strip()),
        )


def get_all_facts() -> dict[str, str]:
    """Return all saved user facts ordered by key."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT key, value FROM facts ORDER BY key ASC"
        ).fetchall()

    return {row["key"]: row["value"] for row in rows}


def delete_fact(key: str) -> bool:
    """Delete a saved user fact by key. Returns True if a row was removed."""
    normalized_key = key.strip().lower()
    if not normalized_key:
        return False

    with _connect() as conn:
        cursor = conn.execute(
            "DELETE FROM facts WHERE key = ?",
            (normalized_key,),
        )
        return cursor.rowcount > 0
