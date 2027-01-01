"""Moving removed files to the trash, restoring them, and purging them after retention."""

import errno
import json
import os
import shutil
from collections.abc import Callable, Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select
from typer.testing import CliRunner, Result

from imvera.catalog import File, FileStatus, Indexer
from imvera.cli import app
from imvera.config import ConfigError, Settings, load_settings, settings_to_yaml
from imvera.deduplication import Removal, find_duplicates, plan_removals, save_groups
from imvera.hashing import perceptual_params
from imvera.storage import AccessMode, Database, open_database
from imvera.trash import (
    AuditAction,
    AuditLogEntry,
    FileOperationError,
    Trash,
    TrashItem,
    TrashRequest,
    TrashStatus,
    purge_checks,
)

type PhotoFactory = Callable[..., Path]
type SettingsFactory = Callable[..., Settings]

PARAMS = perceptual_params(None)


@pytest.fixture
def settings(make_settings: SettingsFactory, tmp_path: Path) -> Settings:
    return make_settings(trash={"directory": str(tmp_path / "trash"), "retention": "7d"})


@pytest.fixture
def db(settings: Settings) -> Iterator[Database]:
    with open_database(settings.catalog.database, AccessMode.WRITE) as database:
        yield database


def scan(db: Database, settings: Settings, root: Path, *, allow_empty: bool = False) -> None:
    indexer = Indexer(settings)
    with db.session() as session:
        indexer.apply(session, indexer.plan(session, [root], allow_empty_roots=allow_empty))


@pytest.fixture
def library(db: Database, settings: Settings, photos: Path, make_photo: PhotoFactory) -> Path:
    """a.jpg and an exact copy, copy/a.jpg (newer, so it is the one removed)."""
    make_photo(photos / "a.jpg", seed=1)
    (photos / "copy").mkdir()
    shutil.copy2(photos / "a.jpg", photos / "copy" / "a.jpg")
    os.utime(photos / "copy" / "a.jpg", ns=(1, 2_000_000_000_000_000_000))
    scan(db, settings, photos)
    with db.session() as session, session.begin():
        save_groups(
            session, find_duplicates(session, settings.deduplication, perceptual_params=PARAMS)
        )
    return photos


def only_removal(db: Database) -> Removal:
    with db.session() as session, session.begin():
        (removal,) = plan_removals(session, ["exact"]).removals
    return removal


def request(removal: Removal) -> TrashRequest:
    return TrashRequest(
        file_id=removal.file_id,
        image_id=removal.image_id,
        path=removal.path,
        sha256=removal.sha256,
        keeper_image_id=removal.keeper_image_id,
        keeper_path=removal.keeper_path,
        keeper_size_bytes=removal.keeper_size_bytes,
        reason=removal.reason,
    )


def trash_of(settings: Settings) -> Trash:
    return Trash(settings.trash, chunk_size=settings.hashing.chunk_size)


def file_status(db: Database, path: Path) -> FileStatus:
    with db.session() as session:
        return session.scalars(select(File.status).where(File.path == str(path))).one()


def audit_actions(db: Database) -> list[AuditAction]:
    with db.session() as session:
        return list(session.scalars(select(AuditLogEntry.action).order_by(AuditLogEntry.id)))


def test_move_to_trash_verifies_records_and_keeps_timestamps(
    db: Database, settings: Settings, library: Path
) -> None:
    copy = library / "copy" / "a.jpg"
    content, mtime = copy.read_bytes(), copy.stat().st_mtime_ns

    with db.session() as session:
        item = trash_of(settings).move(session, request(only_removal(db)))

    trashed = Path(item.trash_path)
    assert not copy.exists()
    assert (library / "a.jpg").exists()
    assert trashed.parent.parent == settings.trash.path
    assert trashed.read_bytes() == content
    assert trashed.stat().st_mtime_ns == mtime
    assert item.status is TrashStatus.TRASHED
    assert item.purge_after - item.trashed_at == timedelta(days=7)
    assert file_status(db, copy) is FileStatus.TRASHED
    with db.session() as session:
        (entry,) = session.scalars(select(AuditLogEntry))
    assert (entry.action, entry.source, entry.destination) == (
        AuditAction.TRASH,
        str(copy),
        str(trashed),
    )
    assert entry.sha256_before == entry.sha256_after == item.sha256


def test_a_file_changed_since_the_scan_is_not_moved(
    db: Database, settings: Settings, library: Path, make_photo: PhotoFactory
) -> None:
    removal = only_removal(db)
    make_photo(library / "copy" / "a.jpg", seed=5)

    with db.session() as session, pytest.raises(FileOperationError, match="SHA-256 differs"):
        trash_of(settings).move(session, request(removal))

    assert (library / "copy" / "a.jpg").exists()
    assert not settings.trash.path.exists() or not any(settings.trash.path.iterdir())
    assert audit_actions(db) == []


def test_nothing_is_moved_when_the_keeper_is_gone(
    db: Database, settings: Settings, library: Path
) -> None:
    removal = only_removal(db)
    (library / "a.jpg").unlink()

    with db.session() as session, pytest.raises(FileOperationError, match="keeper"):
        trash_of(settings).move(session, request(removal))

    assert (library / "copy" / "a.jpg").exists()


def test_symlinks_are_not_moved(db: Database, settings: Settings, library: Path) -> None:
    removal = only_removal(db)
    copy = library / "copy" / "a.jpg"
    copy.unlink()
    copy.symlink_to(library / "a.jpg")

    with db.session() as session, pytest.raises(FileOperationError, match="symlink"):
        trash_of(settings).move(session, request(removal))

    assert copy.is_symlink()


def test_move_across_filesystems_copies_verifies_then_removes(
    db: Database, settings: Settings, library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = library / "copy" / "a.jpg"
    content, mtime = copy.read_bytes(), copy.stat().st_mtime_ns
    real_link = os.link

    def cross_device_link(src: Any, dst: Any, **kwargs: Any) -> None:
        if Path(src) == copy:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        real_link(src, dst, **kwargs)

    monkeypatch.setattr(os, "link", cross_device_link)

    with db.session() as session:
        item = trash_of(settings).move(session, request(only_removal(db)))

    trashed = Path(item.trash_path)
    assert not copy.exists()
    assert trashed.read_bytes() == content
    assert trashed.stat().st_mtime_ns == mtime
    assert [p.name for p in trashed.parent.iterdir()] == ["a.jpg"]  # no partial copy left


def test_restore_moves_the_file_back(db: Database, settings: Settings, library: Path) -> None:
    copy = library / "copy" / "a.jpg"
    content = copy.read_bytes()
    trash = trash_of(settings)
    with db.session() as session:
        item = trash.move(session, request(only_removal(db)))
        trash.restore(session, item)

    assert copy.read_bytes() == content
    assert not Path(item.trash_path).parent.exists()
    assert item.status is TrashStatus.RESTORED
    assert file_status(db, copy) is FileStatus.PRESENT
    assert audit_actions(db) == [AuditAction.TRASH, AuditAction.RESTORE]


def test_restore_never_overwrites(
    db: Database, settings: Settings, library: Path, make_photo: PhotoFactory
) -> None:
    copy = library / "copy" / "a.jpg"
    trash = trash_of(settings)
    with db.session() as session:
        item = trash.move(session, request(only_removal(db)))
        make_photo(copy, seed=9)
        replacement = copy.read_bytes()

        with pytest.raises(FileOperationError, match="already exists"):
            trash.restore(session, item)

    assert copy.read_bytes() == replacement
    assert Path(item.trash_path).exists()


def test_purge_waits_for_the_retention_period(
    db: Database, settings: Settings, library: Path
) -> None:
    with db.session() as session:
        item = trash_of(settings).move(session, request(only_removal(db)))
        with session.begin():
            assert purge_checks(session) == []
            (check,) = purge_checks(session, item.purge_after)
        assert check.blocked is None

        trash_of(settings).purge(session, check.item)

    assert not Path(item.trash_path).exists()
    assert not Path(item.trash_path).parent.exists()
    assert file_status(db, library / "copy" / "a.jpg") is FileStatus.DELETED
    assert audit_actions(db) == [AuditAction.TRASH, AuditAction.PURGE]
    with db.session() as session:
        assert session.get_one(TrashItem, item.id).status is TrashStatus.PURGED


def test_purge_keeps_the_last_copy_of_a_picture(
    db: Database, settings: Settings, library: Path
) -> None:
    with db.session() as session:
        item = trash_of(settings).move(session, request(only_removal(db)))
    (library / "a.jpg").unlink()  # the keeper is gone after all
    scan(db, settings, library, allow_empty=True)

    with db.session() as session, session.begin():
        (check,) = purge_checks(session, item.purge_after)

    assert check.blocked is not None
    assert "no other copy" in check.blocked


def test_scans_leave_trashed_files_alone_and_skip_the_trash(
    db: Database, make_settings: SettingsFactory, library: Path
) -> None:
    # A trash inside the scan root must not be indexed.
    settings = make_settings(trash={"directory": str(library / "trash"), "retention": "7d"})
    with db.session() as session:
        trash_of(settings).move(session, request(only_removal(db)))

    scan(db, settings, library)

    with db.session() as session:
        paths = dict(session.execute(select(File.path, File.status)).all())
    assert paths == {
        str(library / "a.jpg"): FileStatus.PRESENT,
        str(library / "copy" / "a.jpg"): FileStatus.TRASHED,
    }


def test_a_file_back_at_a_trashed_path_is_present_again(
    db: Database, settings: Settings, library: Path
) -> None:
    copy = library / "copy" / "a.jpg"
    with db.session() as session:
        item = trash_of(settings).move(session, request(only_removal(db)))
    shutil.copy2(item.trash_path, copy)  # put back by hand

    scan(db, settings, library)

    assert file_status(db, copy) is FileStatus.PRESENT


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("30d", timedelta(days=30)),
        ("2w", timedelta(weeks=2)),
        ("1d12h", timedelta(days=1, hours=12)),
        ("0d", timedelta(0)),
        ("P3D", timedelta(days=3)),
    ],
)
def test_retention_accepts_durations(text: str, expected: timedelta) -> None:
    settings = load_settings(overrides={"trash": {"retention": text}})

    assert settings.trash.retention == expected
    reloaded = load_settings(
        overrides={"trash": {"retention": settings.model_dump(mode="json")["trash"]["retention"]}}
    )
    assert reloaded.trash.retention == expected


@pytest.mark.parametrize("text", ["-1d", "soon", "3 fortnights"])
def test_retention_rejects_nonsense(text: str) -> None:
    with pytest.raises(ConfigError):
        load_settings(overrides={"trash": {"retention": text}})


def test_default_trash_settings() -> None:
    settings = load_settings()

    assert settings.trash.path == Path.home() / ".local/share/imvera/trash"
    assert settings.trash.retention == timedelta(days=30)
    assert "retention: 30d" in settings_to_yaml(settings)


def test_trash_defaults_to_the_catalog_directory(tmp_path: Path) -> None:
    catalog = {"database": str(tmp_path / "data" / "catalog.db")}

    beside = load_settings(overrides={"catalog": catalog})
    explicit = load_settings(
        overrides={"catalog": catalog, "trash": {"directory": str(tmp_path / "elsewhere")}}
    )

    assert beside.trash.path == tmp_path / "data" / "trash"
    assert explicit.trash.path == tmp_path / "elsewhere"
    # `config show` output loads back to the same place.
    assert load_settings(overrides=beside.model_dump(mode="json")).trash.path == beside.trash.path


# --- CLI ---------------------------------------------------------------------------------


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(
        "catalog:\n  database: catalog.db\n  workers: 2\nmetadata:\n  read_exif: false\n"
        "trash:\n  directory: trash\n  retention: 0d\n"
    )
    return path


@pytest.fixture
def invoke(config_file: Path) -> Callable[..., Result]:
    runner = CliRunner()

    def run(*args: str | Path, expect: int = 0) -> Result:
        result = runner.invoke(app, ["--config", str(config_file), *map(str, args)])
        assert result.exit_code == expect, result.output
        return result

    return run


def as_json(result: Result) -> Any:
    return json.loads(result.stdout)


def test_remove_approve_restore_and_purge_from_the_cli(
    invoke: Callable[..., Result], photos: Path, make_photo: PhotoFactory, tmp_path: Path
) -> None:
    make_photo(photos / "a.jpg", seed=1, size=(1200, 900), quality=95)
    shutil.copy2(photos / "a.jpg", photos / "a-copy.jpg")
    os.utime(photos / "a-copy.jpg", ns=(1, 2_000_000_000_000_000_000))
    make_photo(photos / "a-small.jpg", seed=1, size=(600, 450), quality=60)
    invoke("scan", photos)
    invoke("duplicates", "find")

    preview = as_json(invoke("duplicates", "remove", "--dry-run", "--format", "json"))
    assert [Path(r["path"]).name for r in preview["removed"]] == ["a-copy.jpg"]
    assert (photos / "a-copy.jpg").exists()
    (pending,) = preview["awaiting_approval"]
    assert pending["kind"] == "near"

    first = as_json(invoke("duplicates", "remove", "--format", "json"))
    assert [Path(r["path"]).name for r in first["removed"]] == ["a-copy.jpg"]
    assert not (photos / "a-copy.jpg").exists()
    assert Path(first["removed"][0]["trash_path"]).is_relative_to(tmp_path / "trash")

    listed = invoke("duplicates", "list").stdout
    assert "needs approval" in listed
    invoke("duplicates", "approve", str(pending["group_id"]))
    assert "trash  " + str(photos / "a-small.jpg") in invoke("duplicates", "list").stdout

    second = as_json(invoke("duplicates", "remove", "--format", "json"))
    assert [(Path(r["path"]).name, r["approved"]) for r in second["removed"]] == [
        ("a-small.jpg", True)
    ]
    assert as_json(invoke("duplicates", "remove", "--format", "json"))["removed"] == []

    trash = as_json(invoke("trash", "list", "--format", "json"))
    assert sorted(Path(i["original_path"]).name for i in trash) == ["a-copy.jpg", "a-small.jpg"]

    restored = as_json(invoke("restore", photos / "a-small.jpg", "--format", "json"))
    assert [Path(i["original_path"]).name for i in restored["restored"]] == ["a-small.jpg"]
    assert (photos / "a-small.jpg").exists()
    invoke("restore", photos / "a-small.jpg", expect=1)  # no longer in the trash

    purged = as_json(invoke("trash", "purge", "--format", "json"))
    assert [Path(i["original_path"]).name for i in purged["purged"]] == ["a-copy.jpg"]
    assert as_json(invoke("trash", "list", "--format", "json")) == []
    assert "in the trash" in invoke("stats").stdout


def test_approve_needs_group_ids_or_all(invoke: Callable[..., Result]) -> None:
    assert "Pass group ids or --all" in invoke("duplicates", "approve", expect=1).output
    assert (
        "exactly one group"
        in invoke("duplicates", "approve", "--all", "--keep", "x", expect=1).output
    )
