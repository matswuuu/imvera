"""SQLite storage: the declarative base, engines, sessions and schema migrations.

SQLite is the authoritative catalog. The schema changes only through the Alembic
migrations in `migrations/`; application code never calls `create_all`.
"""

from imvera.storage.base import Base
from imvera.storage.database import (
    AccessMode,
    CatalogNotFoundError,
    Database,
    SchemaOutdatedError,
    open_database,
    open_scratch_database,
)
from imvera.storage.engine import create_memory_engine, create_sqlite_engine
from imvera.storage.migrations import (
    MigrationError,
    SchemaStatus,
    check_foreign_keys,
    current_revision,
    head_revision,
    schema_status,
    upgrade_database,
)
from imvera.storage.types import UTCDateTime, string_enum, utcnow

__all__ = [
    "AccessMode",
    "Base",
    "CatalogNotFoundError",
    "Database",
    "MigrationError",
    "SchemaOutdatedError",
    "SchemaStatus",
    "UTCDateTime",
    "check_foreign_keys",
    "create_memory_engine",
    "create_sqlite_engine",
    "current_revision",
    "head_revision",
    "open_database",
    "open_scratch_database",
    "schema_status",
    "string_enum",
    "upgrade_database",
    "utcnow",
]
