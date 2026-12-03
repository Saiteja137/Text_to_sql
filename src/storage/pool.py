"""Thread-safe SQLite connection pooling and WAL configuration for local concurrency."""

from __future__ import annotations

import queue
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote


def readonly_uri(path: Path) -> str:
    absolute_path = path.resolve()
    return f"file:{quote(str(absolute_path).replace(chr(92), '/'), safe='/:')}?mode=ro"


def open_readonly_connection(path: Path, timeout_seconds: float = 5.0) -> sqlite3.Connection:
    connection = sqlite3.connect(
        readonly_uri(path),
        uri=True,
        timeout=timeout_seconds,
        check_same_thread=False,
    )
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA query_only = ON")
        connection.execute("PRAGMA trusted_schema = OFF")
        connection.execute(f"PRAGMA busy_timeout = {max(1, int(timeout_seconds * 1000))}")
        if hasattr(sqlite3, "SQLITE_DBCONFIG_DQS_DML") and hasattr(connection, "setconfig"):
            connection.setconfig(sqlite3.SQLITE_DBCONFIG_DQS_DML, False)
    except sqlite3.Error:
        connection.close()
        raise
    return connection


def enable_wal_mode(path: Path) -> None:
    """Enable WAL mode on state/tracking SQLite databases for concurrent reads and writes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=5.0)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA busy_timeout = 5000")
    finally:
        conn.close()


class ReadOnlyConnectionPool:
    def __init__(self, path: Path, *, max_size: int = 16) -> None:
        self.path = path.resolve()
        self.max_size = max(1, max_size)
        self._pool: queue.LifoQueue[sqlite3.Connection] = queue.LifoQueue(maxsize=self.max_size)

    @contextmanager
    def acquire(self, timeout_seconds: float = 5.0) -> Iterator[sqlite3.Connection]:
        conn: sqlite3.Connection | None = None
        try:
            conn = self._pool.get_nowait()
            conn.execute(f"PRAGMA busy_timeout = {max(1, int(timeout_seconds * 1000))}")
        except (queue.Empty, sqlite3.Error):
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            conn = open_readonly_connection(self.path, timeout_seconds)

        try:
            yield conn
        finally:
            try:
                conn.set_authorizer(None)
                conn.set_progress_handler(None, 0)
                conn.execute("PRAGMA query_only = OFF")
                temp_views = [
                    row[0] for row in conn.execute("SELECT name FROM sqlite_temp_master WHERE type = 'view'").fetchall()
                ]
                for view in temp_views:
                    quoted = '"' + view.replace('"', '""') + '"'
                    conn.execute(f"DROP VIEW IF EXISTS temp.{quoted}")
                conn.execute("PRAGMA query_only = ON")
                self._pool.put_nowait(conn)
            except (queue.Full, sqlite3.Error):
                try:
                    conn.close()
                except sqlite3.Error:
                    pass

    def close_all(self) -> None:
        while True:
            try:
                conn = self._pool.get_nowait()
                conn.close()
            except (queue.Empty, sqlite3.Error):
                break


_POOLS_LOCK = threading.Lock()
_RO_POOLS: dict[Path, ReadOnlyConnectionPool] = {}


def get_readonly_pool(path: Path) -> ReadOnlyConnectionPool:
    resolved = path.resolve()
    with _POOLS_LOCK:
        pool = _RO_POOLS.get(resolved)
        if pool is None:
            pool = ReadOnlyConnectionPool(resolved)
            _RO_POOLS[resolved] = pool
        return pool


def close_all_pools() -> None:
    with _POOLS_LOCK:
        for pool in _RO_POOLS.values():
            pool.close_all()
        _RO_POOLS.clear()
