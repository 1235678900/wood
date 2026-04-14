from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Any, Iterator


class DatabaseManager:
    """Central SQLite access point."""

    def __init__(self, db_path: str | Path, schema_path: str | Path, timeout: float = 30.0):
        self.db_path = Path(db_path)
        self.schema_path = Path(schema_path)
        self.timeout = timeout

    def initialize(self) -> None:
        """Create the database file and core tables if needed."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        schema_sql = self.schema_path.read_text(encoding="utf-8")
        with sqlite3.connect(self.db_path, timeout=self.timeout) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON;")
            connection.executescript(schema_sql)
            connection.commit()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured SQLite connection."""
        connection = sqlite3.connect(self.db_path, timeout=self.timeout)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON;")
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> int:
        with self.connect() as connection:
            cursor = connection.execute(query, params)
            return int(cursor.rowcount)

    def execute_and_return_id(self, query: str, params: tuple[Any, ...] = ()) -> int:
        with self.connect() as connection:
            cursor = connection.execute(query, params)
            return int(cursor.lastrowid)

    def execute_many(self, query: str, seq_of_params: list[tuple[Any, ...]]) -> int:
        """Execute the same statement with multiple parameter sets."""
        with self.connect() as connection:
            cursor = connection.executemany(query, seq_of_params)
            return int(cursor.rowcount)

    def execute_script(self, script: str) -> None:
        """Execute raw SQL script against the active database."""
        with self.connect() as connection:
            connection.executescript(script)

    def fetch_one(self, query: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(query, params).fetchone()
        return dict(row) if row else None

    def fetch_all(self, query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def fetch_scalar(self, query: str, params: tuple[Any, ...] = (), default: Any = None) -> Any:
        """Return the first column of the first row, or a default value."""
        with self.connect() as connection:
            row = connection.execute(query, params).fetchone()
        if row is None:
            return default
        return row[0]
