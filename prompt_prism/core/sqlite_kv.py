"""Thread-safe SQLite key-value store with bounded in-memory fallback."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional, Tuple, Union

_READ_ONLY_SELECT_RE = re.compile(r"^\s*SELECT\b", re.IGNORECASE)


class SQLiteKVCache:
    """Thread-safe JSON key-value store backed by WAL SQLite or a bounded in-memory LRU.

    Uses a single lock-guarded SQLite connection with explicit lifecycle management
    (``close()`` / context manager) so file descriptors are never leaked under
    multi-threaded workloads. When ``db_path`` is provided, no duplicate unbounded
    in-memory dict is maintained unless SQLite initialization fails under
    ``raise_on_error=False``, in which case the cache degrades cleanly to a
    bounded in-memory LRU with a ``UserWarning``.
    """

    def __init__(
        self,
        db_path: Optional[Union[str, Path]] = None,
        *,
        table: str = "kv_cache",
        timeout: float = 30.0,
        warning_prefix: str = "SQLiteKVCache",
        max_memory_entries: int = 10_000,
        raise_on_error: bool = False,
    ) -> None:
        if not isinstance(table, str) or not table.isidentifier():
            raise ValueError(
                f"SQLiteKVCache table name must be a valid SQL identifier, got {table!r}."
            )
        if timeout <= 0:
            raise ValueError(f"SQLiteKVCache timeout must be > 0, got {timeout!r}.")
        if max_memory_entries < 1:
            raise ValueError(
                f"max_memory_entries must be >= 1, got {max_memory_entries!r}."
            )

        self.db_path: Optional[Path] = Path(db_path) if db_path is not None else None
        self.raise_on_error: bool = bool(raise_on_error)
        self._table: str = table
        self._timeout: float = float(timeout)
        self._warning_prefix: str = warning_prefix
        self._max_memory_entries: int = int(max_memory_entries)
        self._lock = threading.Lock()
        self._warned_sqlite_error: bool = False
        self._closed: bool = False
        self._conn: Optional[sqlite3.Connection] = None
        self._memory: Optional[OrderedDict[str, str]] = (
            OrderedDict() if self.db_path is None else None
        )

        if self.db_path is not None:
            self._init_sqlite()

    def _warn_once(self, message: str) -> None:
        """Emit at most one UserWarning per cache instance across all threads."""
        should_warn = False
        with self._lock:
            if not self._warned_sqlite_error:
                self._warned_sqlite_error = True
                should_warn = True
        if should_warn:
            warnings.warn(
                f"{self._warning_prefix}: {message}",
                UserWarning,
                stacklevel=3,
            )

    def _init_sqlite(self) -> None:
        if self.db_path is None:
            return
        conn: Optional[sqlite3.Connection] = None
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=self._timeout,
                check_same_thread=False,
            )
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute(f"PRAGMA busy_timeout={int(self._timeout * 1000)};")
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {self._table} (
                    cache_key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """)
            conn.commit()
            with self._lock:
                self._conn = conn
        except (sqlite3.Error, OSError) as exc:
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            if self.raise_on_error:
                if isinstance(exc, sqlite3.Error):
                    raise
                raise sqlite3.OperationalError(
                    f"SQLite initialization failed: {exc}"
                ) from exc
            with self._lock:
                self._memory = OrderedDict()
            self._warn_once(
                f"SQLite initialization failed ({exc}); degraded to bounded in-memory LRU "
                f"(max_memory_entries={self._max_memory_entries})."
            )

    @staticmethod
    def hash_key(payload: Any) -> str:
        """Return a deterministic SHA-256 hex digest over canonical ASCII JSON."""
        serialized = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def get_json(self, key: str) -> Optional[Any]:
        """Retrieve and JSON-decode the value stored under ``key``, or ``None``."""
        raw: Optional[str] = None
        sqlite_err: Optional[sqlite3.Error] = None
        with self._lock:
            if self._closed:
                if self.raise_on_error:
                    sqlite_err = sqlite3.ProgrammingError(
                        "Cannot read from a closed SQLiteKVCache."
                    )
            elif self._memory is not None:
                raw = self._memory.get(key)
                if raw is not None:
                    self._memory.move_to_end(key)
            elif self._conn is not None:
                try:
                    # self._table is validated with str.isidentifier() in __init__.
                    query = f"SELECT value_json FROM {self._table} WHERE cache_key = ?"  # nosec B608
                    row = self._conn.execute(query, (key,)).fetchone()
                    if row is not None:
                        raw = str(row[0])
                except sqlite3.Error as exc:
                    sqlite_err = exc
            elif self.raise_on_error:
                sqlite_err = sqlite3.ProgrammingError(
                    "Cannot read from a closed or uninitialized SQLiteKVCache."
                )

        if sqlite_err is not None:
            if self.raise_on_error:
                raise sqlite_err
            self._warn_once(f"SQLite read error: {sqlite_err}")
            return None
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            if self.raise_on_error:
                raise sqlite3.DataError(
                    f"Corrupt cached JSON for key {key!r}: {exc}"
                ) from exc
            return None

    def set_json(self, key: str, value: Any) -> None:
        """JSON-encode and persist ``value`` under ``key`` (rejecting NaN/Inf)."""
        raw = json.dumps(value, ensure_ascii=True, allow_nan=False, default=str)
        sqlite_err: Optional[sqlite3.Error] = None
        with self._lock:
            if self._closed:
                if self.raise_on_error:
                    sqlite_err = sqlite3.ProgrammingError(
                        "Cannot write to a closed SQLiteKVCache."
                    )
            elif self._memory is not None:
                self._memory[key] = raw
                self._memory.move_to_end(key)
                while len(self._memory) > self._max_memory_entries:
                    self._memory.popitem(last=False)
            elif self._conn is not None:
                try:
                    self._conn.execute(
                        f"""
                        INSERT OR REPLACE INTO {self._table} (cache_key, value_json)
                        VALUES (?, ?)
                        """,
                        (key, raw),
                    )
                    self._conn.commit()
                except sqlite3.Error as exc:
                    sqlite_err = exc
            elif self.raise_on_error:
                sqlite_err = sqlite3.ProgrammingError(
                    "Cannot write to a closed or uninitialized SQLiteKVCache."
                )

        if sqlite_err is not None:
            if self.raise_on_error:
                raise sqlite_err
            self._warn_once(f"SQLite write error: {sqlite_err}")

    def table_exists(self, table_name: str) -> bool:
        """Return True if ``table_name`` exists in the backing SQLite database."""
        sqlite_err: Optional[sqlite3.Error] = None
        found = False
        with self._lock:
            if self._closed:
                if self.raise_on_error:
                    sqlite_err = sqlite3.ProgrammingError(
                        "Cannot inspect tables on a closed SQLiteKVCache."
                    )
            elif self._conn is not None:
                try:
                    row = self._conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
                        (table_name,),
                    ).fetchone()
                    found = row is not None
                except sqlite3.Error as exc:
                    sqlite_err = exc
            elif self.db_path is not None and self.raise_on_error:
                sqlite_err = sqlite3.ProgrammingError(
                    "Cannot inspect tables on a closed or uninitialized SQLiteKVCache."
                )
        if sqlite_err is not None:
            if self.raise_on_error:
                raise sqlite_err
            self._warn_once(f"SQLite metadata query error: {sqlite_err}")
        return found

    def query_one(
        self, sql: str, params: Tuple[Any, ...] = ()
    ) -> Optional[Tuple[Any, ...]]:
        """Execute a read-only single-row ``SELECT`` SQL query under the cache lock."""
        if (
            not isinstance(sql, str)
            or ";" in sql
            or not _READ_ONLY_SELECT_RE.match(sql)
        ):
            raise ValueError(
                "SQLiteKVCache.query_one() only permits a single read-only SELECT statement "
                "without semicolons."
            )

        sqlite_err: Optional[sqlite3.Error] = None
        row: Optional[Tuple[Any, ...]] = None
        with self._lock:
            if self._closed:
                if self.raise_on_error:
                    sqlite_err = sqlite3.ProgrammingError(
                        "Cannot query a closed SQLiteKVCache."
                    )
            elif self._conn is not None:
                prev_row: Any = None
                try:
                    prev_row = self._conn.execute("PRAGMA query_only;").fetchone()
                except sqlite3.Error:
                    prev_row = None
                was_query_only = bool(prev_row and prev_row[0])
                try:
                    self._conn.execute("PRAGMA query_only = ON;")
                    fetched = self._conn.execute(sql, params).fetchone()
                    row = tuple(fetched) if fetched is not None else None
                except sqlite3.Error as exc:
                    sqlite_err = exc
                finally:
                    if not was_query_only:
                        try:
                            self._conn.execute("PRAGMA query_only = OFF;")
                        except sqlite3.Error:
                            pass
            elif self.db_path is not None and self.raise_on_error:
                sqlite_err = sqlite3.ProgrammingError(
                    "Cannot query a closed or uninitialized SQLiteKVCache."
                )
        if sqlite_err is not None:
            if self.raise_on_error:
                raise sqlite_err
            self._warn_once(f"SQLite read error: {sqlite_err}")
            return None
        return row

    def close(self) -> None:
        """Close the persistent SQLite connection cleanly."""
        sqlite_err: Optional[sqlite3.Error] = None
        with self._lock:
            self._closed = True
            if self._conn is not None:
                try:
                    self._conn.close()
                except sqlite3.Error as exc:
                    sqlite_err = exc
                finally:
                    self._conn = None
        if sqlite_err is not None and self.raise_on_error:
            raise sqlite_err

    def __enter__(self) -> SQLiteKVCache:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = ["SQLiteKVCache"]
