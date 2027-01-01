"""SQLite engine construction."""

import sqlite3
from pathlib import Path
from urllib.parse import quote

from sqlalchemy import URL, Connection, Engine, create_engine, event
from sqlalchemy.pool import ConnectionPoolEntry, StaticPool


def create_sqlite_engine(
    path: Path,
    *,
    readonly: bool = False,
    foreign_keys: bool = True,
) -> Engine:
    """Create an engine for the catalog file at `path`.

    `readonly` opens the file with SQLite's `mode=ro`, so nothing can write to it.
    """
    if readonly:
        url = URL.create(
            "sqlite+pysqlite",
            database=f"file:{quote(str(path))}",
            query={"mode": "ro", "uri": "true"},
        )
    else:
        url = URL.create("sqlite+pysqlite", database=str(path))
    engine = create_engine(url)
    _install_listeners(engine, readonly=readonly, foreign_keys=foreign_keys, wal=not readonly)
    return engine


def create_memory_engine(
    connection: sqlite3.Connection | None = None, *, foreign_keys: bool = True
) -> Engine:
    """An engine over a private in-memory database: `connection` (which must have been
    opened with check_same_thread=False), or a new, empty one."""
    memory = connection or sqlite3.connect(":memory:", check_same_thread=False)
    engine = create_engine("sqlite+pysqlite://", creator=lambda: memory, poolclass=StaticPool)
    _install_listeners(engine, readonly=False, foreign_keys=foreign_keys, wal=False)
    return engine


def snapshot_connection(path: Path) -> sqlite3.Connection:
    """An in-memory copy of the catalog at `path`, read through a read-only connection."""
    memory = sqlite3.connect(":memory:", check_same_thread=False)
    source = sqlite3.connect(f"file:{quote(str(path))}?mode=ro", uri=True)
    try:
        source.backup(memory)
    finally:
        source.close()
    return memory


def _install_listeners(engine: Engine, *, readonly: bool, foreign_keys: bool, wal: bool) -> None:
    """SQLAlchemy, not the sqlite3 driver, emits BEGIN, so DDL is transactional and writers
    take the lock up front (BEGIN IMMEDIATE) instead of failing to upgrade a read lock."""
    begin_statement = "BEGIN" if readonly else "BEGIN IMMEDIATE"

    @event.listens_for(engine, "connect")
    def _on_connect(dbapi_connection: sqlite3.Connection, _record: ConnectionPoolEntry) -> None:
        # Stop the driver from issuing its own BEGIN; see the "begin" listener below.
        dbapi_connection.isolation_level = None
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute(f"PRAGMA foreign_keys = {'ON' if foreign_keys else 'OFF'}")
            cursor.execute("PRAGMA busy_timeout = 30000")
            if wal:
                cursor.execute("PRAGMA journal_mode = WAL")
                cursor.execute("PRAGMA synchronous = NORMAL")
        finally:
            cursor.close()

    @event.listens_for(engine, "begin")
    def _on_begin(connection: Connection) -> None:
        connection.exec_driver_sql(begin_statement)
