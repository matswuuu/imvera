"""Open the catalog database in the mode a command needs."""

from enum import StrEnum
from pathlib import Path
from types import TracebackType
from typing import Self

from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from imvera.errors import ImveraError
from imvera.storage.engine import create_memory_engine, create_sqlite_engine, snapshot_connection
from imvera.storage.migrations import schema_status, upgrade_database, upgrade_engine


class CatalogNotFoundError(ImveraError):
    pass


class SchemaOutdatedError(ImveraError):
    pass


class AccessMode(StrEnum):
    WRITE = "write"
    """Create the catalog or upgrade its schema if needed; writes allowed."""
    MODIFY = "modify"
    """The catalog must exist; its schema is upgraded if needed; writes allowed."""
    READ = "read"
    """The catalog must exist at the current schema; opened read-only."""
    PREVIEW = "preview"
    """For --dry-run. Never touches the catalog file: a missing catalog is treated as an
    empty one, and an outdated one is upgraded in an in-memory copy."""


class Database:
    def __init__(self, engine: Engine, *, path: Path | None, readonly: bool) -> None:
        self.engine = engine
        self.path = path
        """The catalog file, or None for an in-memory database (scratch or snapshot)."""
        self.readonly = readonly
        self._sessions = sessionmaker(engine, expire_on_commit=False)

    def session(self) -> Session:
        return self._sessions()

    def close(self) -> None:
        self.engine.dispose()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def open_database(path: Path, mode: AccessMode) -> Database:
    if mode in (AccessMode.MODIFY, AccessMode.READ) and not path.exists():
        msg = f"No catalog at {path}. Run `imvera scan` to create one."
        raise CatalogNotFoundError(msg)
    if mode in (AccessMode.WRITE, AccessMode.MODIFY):
        upgrade_database(path)
        return Database(create_sqlite_engine(path), path=path, readonly=False)

    status = schema_status(path)
    if mode is AccessMode.PREVIEW:
        if not status.exists:
            return open_scratch_database()
        if not status.up_to_date:
            return _open_upgraded_snapshot(path)
    elif not status.up_to_date:
        msg = (
            f"Catalog {path} is at schema revision {status.current or 'none'}, expected "
            f"{status.head}. Run `imvera init` to upgrade it."
        )
        raise SchemaOutdatedError(msg)
    return Database(create_sqlite_engine(path, readonly=True), path=path, readonly=True)


def open_scratch_database() -> Database:
    """A private, empty in-memory catalog at the current schema. Nothing touches disk."""
    engine = create_memory_engine(foreign_keys=False)
    upgrade_engine(engine)
    return Database(engine, path=None, readonly=False)


def _open_upgraded_snapshot(path: Path) -> Database:
    """An in-memory copy of the catalog at `path`, upgraded to the current schema."""
    engine = create_memory_engine(snapshot_connection(path), foreign_keys=False)
    try:
        upgrade_engine(engine)
    except BaseException:
        engine.dispose()
        raise
    return Database(engine, path=None, readonly=False)
