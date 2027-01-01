from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy import select, text
from sqlalchemy.exc import OperationalError, StatementError

# Registers every table on Base.metadata, like migrations/env.py does.
from imvera.catalog import File, FileStatus, Image
from imvera.deduplication import DuplicateGroup
from imvera.storage import (
    AccessMode,
    Base,
    CatalogNotFoundError,
    MigrationError,
    SchemaOutdatedError,
    check_foreign_keys,
    create_sqlite_engine,
    current_revision,
    head_revision,
    open_database,
    schema_status,
    upgrade_database,
    utcnow,
)
from imvera.tagging import Tag

TABLES_UNDER_TEST = (File, Image, DuplicateGroup, Tag)


def test_migrations_match_the_models(tmp_path: Path) -> None:
    """Fails when a model changes without a migration (run `alembic revision --autogenerate`)."""
    path = tmp_path / "catalog.db"
    upgrade_database(path)
    engine = create_sqlite_engine(path, readonly=True)
    try:
        with engine.connect() as connection:
            diff = compare_metadata(MigrationContext.configure(connection), Base.metadata)
    finally:
        engine.dispose()

    assert diff == []


def test_upgrade_creates_the_catalog_and_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "catalog.db"
    assert not schema_status(path).exists

    upgrade_database(path)
    upgrade_database(path)

    status = schema_status(path)
    assert status.up_to_date
    assert status.current == head_revision()


def test_read_mode_requires_an_existing_catalog(tmp_path: Path) -> None:
    with pytest.raises(CatalogNotFoundError):
        open_database(tmp_path / "catalog.db", AccessMode.READ)


def test_read_mode_rejects_an_outdated_schema(tmp_path: Path) -> None:
    path = tmp_path / "catalog.db"
    path.touch()  # exists, but was never migrated

    with pytest.raises(SchemaOutdatedError, match="imvera init"):
        open_database(path, AccessMode.READ)


def test_preview_of_a_missing_catalog_uses_a_scratch_database(tmp_path: Path) -> None:
    path = tmp_path / "catalog.db"

    with open_database(path, AccessMode.PREVIEW) as db, db.session() as session:
        assert session.scalars(select(File)).all() == []
        assert db.path is None

    assert not path.exists()


def test_read_mode_rejects_writes(tmp_path: Path) -> None:
    path = tmp_path / "catalog.db"
    upgrade_database(path)

    with (
        open_database(path, AccessMode.READ) as db,
        db.session() as session,
        pytest.raises(OperationalError, match="readonly"),
    ):
        session.execute(text("DELETE FROM files"))


def test_write_mode_enables_foreign_keys_and_wal(tmp_path: Path) -> None:
    path = tmp_path / "catalog.db"
    with open_database(path, AccessMode.WRITE) as db, db.engine.connect() as connection:
        assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
        assert connection.exec_driver_sql("PRAGMA journal_mode").scalar() == "wal"
    with open_database(path, AccessMode.WRITE) as db:
        assert current_revision(db.engine) == head_revision()


def test_datetimes_round_trip_as_utc(tmp_path: Path) -> None:
    path = tmp_path / "catalog.db"
    local = datetime(2026, 5, 1, 14, 30, tzinfo=timezone(timedelta(hours=2)))
    with open_database(path, AccessMode.WRITE) as db, db.session() as session:
        with session.begin():
            image = Image(sha256="0" * 64, size_bytes=1, analyzed_at=local, created_at=utcnow())
            session.add(image)
        session.expunge_all()

        loaded = session.scalars(select(Image)).one()

    assert loaded.analyzed_at == local
    assert loaded.analyzed_at.tzinfo is UTC


def test_naive_datetimes_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "catalog.db"
    with open_database(path, AccessMode.WRITE) as db, db.session() as session:
        session.add(
            Image(
                sha256="1" * 64,
                size_bytes=1,
                analyzed_at=datetime(2026, 1, 1),
                created_at=utcnow(),
            )
        )
        with pytest.raises(StatementError, match="naive"):
            session.flush()


def test_file_status_is_stored_as_its_value(tmp_path: Path) -> None:
    path = tmp_path / "catalog.db"
    now = utcnow()
    with open_database(path, AccessMode.WRITE) as db, db.session() as session:
        with session.begin():
            image = Image(sha256="2" * 64, size_bytes=1, analyzed_at=now, created_at=now)
            session.add(
                File(
                    path="/x.jpg",
                    image=image,
                    size_bytes=1,
                    mtime_ns=1,
                    device=1,
                    inode=1,
                    status=FileStatus.MISSING,
                    first_seen_at=now,
                    indexed_at=now,
                )
            )
        raw = session.execute(text("SELECT status FROM files")).scalar_one()

    assert raw == "missing"


def test_preview_of_an_outdated_catalog_upgrades_a_copy_in_memory(tmp_path: Path) -> None:
    path = tmp_path / "catalog.db"
    path.touch()  # exists, never migrated

    with open_database(path, AccessMode.PREVIEW) as db, db.session() as session:
        assert session.scalars(select(File)).all() == []
        assert db.path is None

    assert path.stat().st_size == 0
    assert not schema_status(path).up_to_date


def test_modify_mode_requires_an_existing_catalog(tmp_path: Path) -> None:
    with pytest.raises(CatalogNotFoundError):
        open_database(tmp_path / "catalog.db", AccessMode.MODIFY)

    assert not (tmp_path / "catalog.db").exists()


def test_foreign_key_violations_roll_the_transaction_back(tmp_path: Path) -> None:
    path = tmp_path / "catalog.db"
    upgrade_database(path)
    engine = create_sqlite_engine(path, foreign_keys=False)

    def insert_orphan_then_check() -> None:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO files (path, image_id, size_bytes, mtime_ns, device, inode,"
                    " status, first_seen_at, indexed_at)"
                    " VALUES ('/x.jpg', 42, 1, 1, 1, 1, 'present', '2026-01-01', '2026-01-01')"
                )
            )
            check_foreign_keys(connection)

    try:
        with pytest.raises(MigrationError, match="dangling"):
            insert_orphan_then_check()
        with engine.connect() as connection:
            assert connection.execute(text("SELECT count(*) FROM files")).scalar() == 0
    finally:
        engine.dispose()
