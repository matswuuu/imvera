"""Alembic environment for the Imvera catalog.

Run two ways:
- by the application (imvera.storage.migrations), which passes an open connection in
  `config.attributes["connection"]`;
- by the `alembic` CLI, which targets `-x db=PATH` or the configured `catalog.database`.
"""

from logging.config import fileConfig
from pathlib import Path
from typing import Any, Literal

from alembic import context
from alembic.autogenerate.api import AutogenContext
from sqlalchemy import Connection
from sqlalchemy.types import TypeDecorator

import imvera.catalog.schema
import imvera.deduplication.schema
import imvera.quality.schema
import imvera.tagging.schema
import imvera.trash.schema
from imvera.config import find_config_file, load_settings
from imvera.storage import Base, create_sqlite_engine
from imvera.storage.migrations import check_foreign_keys

# Every package that declares tables; importing them fills Base.metadata with the schema.
SCHEMA_MODULES = (
    imvera.catalog.schema,
    imvera.deduplication.schema,
    imvera.quality.schema,
    imvera.tagging.schema,
    imvera.trash.schema,
)

config = context.config
target_metadata = Base.metadata

if config.config_file_name is not None and config.attributes.get("connection") is None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)


def _render_item(type_: str, obj: Any, _autogen_context: AutogenContext) -> str | Literal[False]:
    # Render custom column types as their plain SQLAlchemy base type, so migrations never
    # depend on application code that may change later.
    if type_ == "type" and isinstance(obj, TypeDecorator):
        return f"sa.{obj.impl!r}"
    return False


def _configure(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        render_as_batch=True,  # SQLite can only alter tables by rebuilding them
        render_item=_render_item,
        transactional_ddl=True,  # SQLite DDL is transactional; all-or-nothing upgrades
    )


def _database_path() -> Path:
    if db := context.get_x_argument(as_dictionary=True).get("db"):
        return Path(db).expanduser()
    return load_settings(find_config_file()).catalog.database


def run_migrations_offline() -> None:
    context.configure(
        url=f"sqlite:///{_database_path()}",
        target_metadata=target_metadata,
        literal_binds=True,
        render_as_batch=True,
        render_item=_render_item,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connection = config.attributes.get("connection")
    if isinstance(connection, Connection):
        _configure(connection)
        with context.begin_transaction():
            context.run_migrations()
        return

    path = _database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Foreign keys off: batch-mode table rebuilds would otherwise cascade deletes.
    engine = create_sqlite_engine(path, foreign_keys=False)
    try:
        with engine.begin() as own_connection:
            _configure(own_connection)
            with context.begin_transaction():
                context.run_migrations()
            check_foreign_keys(own_connection)  # before commit: violations roll back
    finally:
        engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
