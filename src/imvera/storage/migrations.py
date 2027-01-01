"""Apply Alembic migrations from application code. The schema only changes through these."""

import logging
from dataclasses import dataclass
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from alembic.util.exc import CommandError
from sqlalchemy import Connection, Engine

from imvera.errors import ImveraError
from imvera.resources import migrations_dir
from imvera.storage.engine import create_sqlite_engine

logger = logging.getLogger(__name__)


class MigrationError(ImveraError):
    pass


def alembic_config(connection: Connection | None = None) -> Config:
    config = Config()
    config.set_main_option("script_location", str(migrations_dir()))
    if connection is not None:
        # migrations/env.py runs on this connection instead of opening its own.
        config.attributes["connection"] = connection
    return config


def head_revision() -> str | None:
    return ScriptDirectory.from_config(alembic_config()).get_current_head()


def current_revision(engine: Engine) -> str | None:
    """Revision the database is at; None for an empty (never migrated) database."""
    with engine.connect() as connection:
        return MigrationContext.configure(connection).get_current_revision()


def known_revision(revision: str) -> bool:
    script = ScriptDirectory.from_config(alembic_config())
    try:
        script.get_revision(revision)
    except CommandError:
        return False
    return True


@dataclass(frozen=True, slots=True)
class SchemaStatus:
    path: Path
    exists: bool
    current: str | None
    head: str | None

    @property
    def up_to_date(self) -> bool:
        return self.exists and self.current == self.head


def schema_status(path: Path) -> SchemaStatus:
    """Where the catalog file's schema stands relative to this version. Reads only."""
    head = head_revision()
    if not path.exists():
        return SchemaStatus(path, exists=False, current=None, head=head)
    engine = create_sqlite_engine(path, readonly=True)
    try:
        return SchemaStatus(path, exists=True, current=current_revision(engine), head=head)
    finally:
        engine.dispose()


def upgrade_engine(engine: Engine) -> None:
    """Upgrade the database behind `engine` to head in a single transaction.

    Foreign keys are verified before the transaction commits, so a migration that would
    leave dangling references is rolled back as a whole.
    """
    try:
        with engine.begin() as connection:
            command.upgrade(alembic_config(connection), "head")
            check_foreign_keys(connection)
    except CommandError as exc:
        msg = f"Cannot upgrade catalog schema: {exc}"
        raise MigrationError(msg) from exc


def check_foreign_keys(connection: Connection) -> None:
    """Raise if any row references a missing parent. Works with foreign keys switched off."""
    violations = connection.exec_driver_sql("PRAGMA foreign_key_check").all()
    if violations:
        sample = ", ".join(
            f"{table} row {rowid} -> {parent}" for table, rowid, parent, _ in violations[:10]
        )
        msg = f"Migration would leave {len(violations)} dangling foreign key(s): {sample}"
        raise MigrationError(msg)


def upgrade_database(path: Path) -> None:
    """Create or upgrade the catalog file at `path` to the newest schema.

    Foreign keys are off while migrating: Alembic's SQLite batch mode rebuilds tables, and
    dropping the old copy with foreign keys on would cascade deletes into child tables.
    They are checked inside the migration transaction instead (see `upgrade_engine`).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_sqlite_engine(path, foreign_keys=False)
    try:
        before = current_revision(engine)
        head = head_revision()
        if before == head:
            return
        if before is not None and not known_revision(before):
            msg = (
                f"Catalog {path} is at schema revision {before}, which this version of "
                "imvera does not know; it was probably written by a newer version."
            )
            raise MigrationError(msg)
        logger.info("Upgrading catalog schema %s -> %s (%s)", before or "empty", head, path)
        upgrade_engine(engine)
    finally:
        engine.dispose()
