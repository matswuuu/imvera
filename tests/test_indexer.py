import os
import shutil
import sqlite3
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from PIL import Image as PILImage
from sqlalchemy import select, update
from sqlalchemy.orm import Session, selectinload

import imvera.catalog.indexer as indexer_module
from imvera.catalog import (
    ChangeKind,
    ContentChange,
    File,
    FileStatus,
    Image,
    Indexer,
    ScanReport,
    ScanRootError,
)
from imvera.catalog.analysis import PixelAnalysis, analyze_pixels
from imvera.catalog.indexer import MAX_ANALYSIS_ATTEMPTS
from imvera.config import Settings
from imvera.hashing import BorderTrim
from imvera.metadata import ExifToolError
from imvera.storage import AccessMode, Database, open_database
from imvera.tagging import TagName, add_manual_tags, tags_for_images

type PhotoFactory = Callable[..., Path]
type SettingsFactory = Callable[..., Settings]


def run_scan(
    db: Database,
    settings: Settings,
    roots: Sequence[Path],
    *,
    force: bool = False,
    dry_run: bool = False,
    allow_empty_roots: bool = False,
    indexer: Indexer | None = None,
) -> ScanReport:
    indexer = indexer or Indexer(settings)
    with db.session() as session:
        plan = indexer.plan(session, roots, force=force, allow_empty_roots=allow_empty_roots)
        if dry_run:
            return ScanReport.from_plan(plan, dry_run=True)
        return indexer.apply(session, plan)


def catalog_files(db: Database) -> dict[str, File]:
    with db.session() as session:
        rows = session.scalars(select(File).options(selectinload(File.image))).all()
        return {Path(row.path).name: row for row in rows}


def image_count(db: Database) -> int:
    with db.session() as session:
        return len(session.scalars(select(Image)).all())


def touch_later(path: Path) -> None:
    """Bump the mtime so the scanner sees a change even within one clock tick."""
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))


@pytest.fixture
def collection(photos: Path, make_photo: PhotoFactory) -> Path:
    make_photo(photos / "a.jpg", seed=1)
    make_photo(photos / "b.png", seed=2)
    make_photo(photos / "sub" / "c.webp", seed=3)
    shutil.copy2(photos / "a.jpg", photos / "sub" / "a-copy.jpg")
    (photos / "notes.txt").write_text("not an image")
    return photos


class FakeExifTool:
    """Stands in for the exiftool binary; `fail` makes every read fail."""

    fail = False

    def __init__(self, executable: str) -> None:
        self.executable = executable

    def read(self, paths: Sequence[Path], _tags: Sequence[str]) -> dict[Path, dict[str, Any]]:
        if FakeExifTool.fail:
            msg = "exiftool crashed"
            raise ExifToolError(msg)
        return {path: {"Make": "FakeMake", "Model": path.stem} for path in paths}


@pytest.fixture
def fake_exiftool(monkeypatch: pytest.MonkeyPatch) -> type[FakeExifTool]:
    monkeypatch.setattr(indexer_module, "ExifTool", FakeExifTool)
    monkeypatch.setattr(FakeExifTool, "fail", False)
    return FakeExifTool


def test_first_scan_catalogs_every_image(
    db: Database, settings: Settings, collection: Path
) -> None:
    report = run_scan(db, settings, [collection])

    assert report.count(ChangeKind.NEW) == 4
    assert report.indexed == 4
    assert report.failures == []
    files = catalog_files(db)
    assert set(files) == {"a.jpg", "b.png", "c.webp", "a-copy.jpg"}
    assert image_count(db) == 3  # a.jpg and its copy share one content row
    assert files["a.jpg"].image_id == files["a-copy.jpg"].image_id
    assert files["a.jpg"].inode == (collection / "a.jpg").stat().st_ino

    a = files["a.jpg"].image
    assert (a.format, a.width, a.height) == ("JPEG", 640, 480)
    assert a.phash is not None
    assert a.dhash is not None
    assert a.pixel_error is None
    assert a.analysis_failures == 0
    assert all(f.status is FileStatus.PRESENT for f in files.values())


def test_rescan_skips_unchanged_files(db: Database, settings: Settings, collection: Path) -> None:
    run_scan(db, settings, [collection])
    before = {name: row.indexed_at for name, row in catalog_files(db).items()}

    report = run_scan(db, settings, [collection])

    assert report.to_index == []
    assert report.unchanged == 4
    assert report.indexed == 0
    assert {name: row.indexed_at for name, row in catalog_files(db).items()} == before


def test_undecodable_files_are_recorded_and_retried_a_few_times(
    db: Database, settings: Settings, photos: Path
) -> None:
    (photos / "broken.jpg").write_bytes(b"not an image")

    reports = [run_scan(db, settings, [photos]) for _ in range(MAX_ANALYSIS_ATTEMPTS + 1)]

    broken = catalog_files(db)["broken.jpg"].image
    assert broken.phash is None
    assert broken.pixel_error is not None
    assert "UnidentifiedImageError" in broken.pixel_error
    assert broken.analysis_failures == MAX_ANALYSIS_ATTEMPTS
    assert [[p.change for p in r.to_index] for r in reports] == [
        [ChangeKind.NEW],
        *[[ChangeKind.RETRY]] * (MAX_ANALYSIS_ATTEMPTS - 1),
        [],
    ]


def test_transient_decode_failure_is_retried_and_cleared(
    db: Database,
    settings: Settings,
    collection: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def flaky(_path: str, _trim: BorderTrim | None = None) -> PixelAnalysis:
        return PixelAnalysis(error="OSError: network hiccup")

    monkeypatch.setattr(indexer_module, "analyze_pixels", flaky)
    run_scan(db, settings, [collection])
    assert catalog_files(db)["a.jpg"].image.pixel_error == "OSError: network hiccup"

    monkeypatch.setattr(indexer_module, "analyze_pixels", analyze_pixels)
    report = run_scan(db, settings, [collection])

    assert report.count(ChangeKind.RETRY) == 4
    image = catalog_files(db)["a.jpg"].image
    assert image.pixel_error is None
    assert image.phash is not None
    assert image.analysis_failures == 0


def test_modified_file_is_reindexed_and_old_content_kept(
    db: Database, settings: Settings, collection: Path, make_photo: PhotoFactory
) -> None:
    run_scan(db, settings, [collection])
    old_image_id = catalog_files(db)["b.png"].image_id

    make_photo(collection / "b.png", seed=99)
    touch_later(collection / "b.png")
    report = run_scan(db, settings, [collection])

    assert [(Path(p.path).name, p.change) for p in report.to_index] == [
        ("b.png", ChangeKind.MODIFIED)
    ]
    new_image_id = catalog_files(db)["b.png"].image_id
    assert new_image_id != old_image_id
    assert report.content_changes == [
        ContentChange(str(collection / "b.png"), old_image_id, new_image_id)
    ]
    assert image_count(db) == 4  # the previous content row is never deleted


def test_content_change_hook_runs_in_the_recording_transaction(
    db: Database, settings: Settings, collection: Path, make_photo: PhotoFactory
) -> None:
    run_scan(db, settings, [collection])
    seen: list[tuple[list[ContentChange], bool]] = []

    def hook(session: Session, changes: Sequence[ContentChange]) -> None:
        seen.append((list(changes), session.in_transaction()))

    make_photo(collection / "b.png", seed=99)
    touch_later(collection / "b.png")
    touch_later(collection / "a.jpg")  # new mtime, same bytes: not a content change
    run_scan(db, settings, [collection], indexer=Indexer(settings, on_content_changed=hook))

    ((changes, in_transaction),) = seen
    assert [Path(change.path).name for change in changes] == ["b.png"]
    assert in_transaction


def test_deleted_file_is_marked_missing_then_reappears(
    db: Database, settings: Settings, collection: Path, tmp_path: Path
) -> None:
    run_scan(db, settings, [collection])
    parked = tmp_path / "parked.png"
    shutil.move(collection / "b.png", parked)

    report = run_scan(db, settings, [collection])

    assert report.missing == [str(collection / "b.png")]
    row = catalog_files(db)["b.png"]
    assert row.status is FileStatus.MISSING
    assert row.missing_since is not None

    shutil.move(parked, collection / "b.png")  # same bytes, same mtime
    report = run_scan(db, settings, [collection])

    assert report.reappeared == [str(collection / "b.png")]
    assert report.to_index == []
    row = catalog_files(db)["b.png"]
    assert row.status is FileStatus.PRESENT
    assert row.missing_since is None


def test_moved_file_keeps_its_content_record_and_tags(
    db: Database, settings: Settings, collection: Path
) -> None:
    run_scan(db, settings, [collection])
    image_id = catalog_files(db)["c.webp"].image_id
    with db.session() as session, session.begin():
        add_manual_tags(session, [image_id], [TagName.parse("character:Raiden Shogun")])

    (collection / "sub" / "c.webp").rename(collection / "c-moved.webp")
    report = run_scan(db, settings, [collection])

    assert report.indexed == 1
    assert report.known_content == 1
    assert report.content_changes == []
    files = catalog_files(db)
    assert files["c-moved.webp"].image_id == image_id
    assert files["c.webp"].status is FileStatus.MISSING
    with db.session() as session:
        (applied,) = tags_for_images(session, [image_id])[image_id]
    assert str(applied.tag) == "character:Raiden Shogun"


def test_replaced_inode_with_same_bytes_and_mtime_is_relinked(
    db: Database, settings: Settings, collection: Path
) -> None:
    run_scan(db, settings, [collection])
    target = collection / "b.png"
    shutil.copy2(target, collection / "b.tmp")
    (collection / "b.tmp").replace(target)  # new inode, same bytes and mtime

    report = run_scan(db, settings, [collection])

    assert report.to_index == []
    assert catalog_files(db)["b.png"].inode == target.stat().st_ino


def test_force_reanalyzes_unchanged_files(
    db: Database, settings: Settings, collection: Path
) -> None:
    run_scan(db, settings, [collection])
    analyzed_before = catalog_files(db)["a.jpg"].image.analyzed_at

    report = run_scan(db, settings, [collection], force=True)

    assert {p.change for p in report.to_index} == {ChangeKind.FORCED}
    assert report.indexed == 4
    assert catalog_files(db)["a.jpg"].image.analyzed_at > analyzed_before


def test_overlapping_roots_index_each_file_once(
    db: Database, settings: Settings, collection: Path
) -> None:
    report = run_scan(db, settings, [collection, collection / "sub", collection])

    assert report.indexed == 4


def test_missing_root_is_an_error(
    db: Database, settings: Settings, collection: Path, tmp_path: Path
) -> None:
    run_scan(db, settings, [collection])

    with pytest.raises(ScanRootError, match="not found"):
        run_scan(db, settings, [tmp_path / "unmounted"])


def test_empty_root_with_cataloged_files_needs_confirmation(
    db: Database, settings: Settings, collection: Path, tmp_path: Path
) -> None:
    run_scan(db, settings, [collection])
    shutil.move(collection, tmp_path / "elsewhere")
    collection.mkdir()  # like a mountpoint with the drive unmounted

    with pytest.raises(ScanRootError, match="Is the drive mounted"):
        run_scan(db, settings, [collection])
    assert {row.status for row in catalog_files(db).values()} == {FileStatus.PRESENT}

    report = run_scan(db, settings, [collection], allow_empty_roots=True)
    assert len(report.missing) == 4


def test_files_no_longer_in_scope_are_marked_missing(
    db: Database, make_settings: SettingsFactory, collection: Path
) -> None:
    run_scan(db, make_settings(), [collection])

    report = run_scan(db, make_settings(scanner={"exclude": ["sub"]}), [collection])

    assert sorted(Path(path).name for path in report.missing) == ["a-copy.jpg", "c.webp"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read any directory")
def test_files_in_unreadable_directories_are_not_marked_missing(
    db: Database, settings: Settings, collection: Path
) -> None:
    run_scan(db, settings, [collection])
    subdirectory = collection / "sub"
    subdirectory.chmod(0)
    try:
        report = run_scan(db, settings, [collection])
    finally:
        subdirectory.chmod(0o755)

    assert report.missing == []
    assert [error.path for error in report.walk_errors] == [str(subdirectory)]


def test_file_changed_after_planning_is_skipped(
    db: Database, settings: Settings, photos: Path, make_photo: PhotoFactory
) -> None:
    make_photo(photos / "a.jpg", seed=1)
    indexer = Indexer(settings)
    with db.session() as session:
        plan = indexer.plan(session, [photos])
        make_photo(photos / "a.jpg", seed=2, size=(100, 100))
        report = indexer.apply(session, plan)

    assert report.indexed == 0
    assert [failure.message for failure in report.failures] == [
        "changed while being indexed; the next scan retries it"
    ]
    assert catalog_files(db) == {}


def test_file_changed_during_analysis_is_skipped(
    db: Database,
    settings: Settings,
    photos: Path,
    make_photo: PhotoFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    make_photo(photos / "a.jpg", seed=1)

    def analyze_then_edit(path: str, trim: BorderTrim | None = None) -> PixelAnalysis:
        result = analyze_pixels(path, trim)
        make_photo(Path(path), seed=2, size=(100, 100))
        return result

    monkeypatch.setattr(indexer_module, "analyze_pixels", analyze_then_edit)
    report = run_scan(db, settings, [photos])

    assert report.indexed == 0
    assert len(report.failures) == 1
    assert image_count(db) == 0


def test_catalog_is_not_locked_while_images_are_analyzed(
    db: Database,
    settings: Settings,
    collection: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another writer must get the lock immediately while a scan decodes images."""
    writer_results: list[str] = []
    one_at_a_time = threading.Lock()  # analysis threads must not contend with each other

    def analyze_with_concurrent_writer(path: str, trim: BorderTrim | None = None) -> PixelAnalysis:
        with one_at_a_time:
            try_to_write()
        return analyze_pixels(path, trim)

    def try_to_write() -> None:
        other = sqlite3.connect(settings.catalog.database, timeout=0, isolation_level=None)
        try:
            other.execute("BEGIN IMMEDIATE")
            other.execute("ROLLBACK")
            writer_results.append("ok")
        except sqlite3.OperationalError as exc:
            writer_results.append(str(exc))
        finally:
            other.close()

    monkeypatch.setattr(indexer_module, "analyze_pixels", analyze_with_concurrent_writer)
    run_scan(db, settings, [collection])

    assert writer_results == ["ok"] * 3


def test_dry_run_on_a_fresh_setup_creates_nothing(settings: Settings, collection: Path) -> None:
    with open_database(settings.catalog.database, AccessMode.PREVIEW) as db:
        report = run_scan(db, settings, [collection], dry_run=True)

    assert report.dry_run
    assert report.count(ChangeKind.NEW) == 4
    assert not settings.catalog.database.exists()


@pytest.mark.usefixtures("fake_exiftool")
def test_exif_is_backfilled_when_reading_is_enabled_later(
    make_settings: SettingsFactory, collection: Path
) -> None:
    settings = make_settings()
    with open_database(settings.catalog.database, AccessMode.WRITE) as db:
        run_scan(db, settings, [collection])
        assert catalog_files(db)["b.png"].image.exif_read_at is None

        with_exif = make_settings(metadata={"read_exif": True})
        report = run_scan(db, with_exif, [collection])
        again = run_scan(db, with_exif, [collection])

        image = catalog_files(db)["b.png"].image
    assert report.count(ChangeKind.RETRY) == 4
    assert again.to_index == []
    assert image.camera_make == "FakeMake"
    assert image.exif_read_at is not None


def test_failed_exif_read_keeps_earlier_exif(
    make_settings: SettingsFactory, collection: Path, fake_exiftool: type[FakeExifTool]
) -> None:
    settings = make_settings(metadata={"read_exif": True})
    with open_database(settings.catalog.database, AccessMode.WRITE) as db:
        run_scan(db, settings, [collection])
        fake_exiftool.fail = True
        run_scan(db, settings, [collection], force=True)
        image = catalog_files(db)["b.png"].image

    assert image.camera_make == "FakeMake"
    assert image.camera_model == "b"
    assert image.exif_error == "exiftool crashed"
    assert image.pixel_error is None
    assert image.analysis_failures == 1


def test_missing_exiftool_fails_before_anything_is_written(
    make_settings: SettingsFactory, collection: Path
) -> None:
    settings = make_settings(metadata={"read_exif": True, "exiftool": "no-such-exiftool"})

    with open_database(settings.catalog.database, AccessMode.WRITE) as db:
        with pytest.raises(ExifToolError, match="not found"):
            run_scan(db, settings, [collection])
        assert catalog_files(db) == {}


@pytest.mark.usefixtures("exiftool_available")
def test_exif_is_read_with_exiftool(
    make_settings: SettingsFactory, photos: Path, make_photo: PhotoFactory
) -> None:
    settings = make_settings(metadata={"read_exif": True})
    exif = PILImage.Exif()
    exif[0x010F] = "TestMake"
    exif[0x0110] = "Test Model"
    exif.get_ifd(0x8769)[0x9003] = "2026:05:01 12:34:56"  # DateTimeOriginal
    make_photo(photos / "a.jpg", exif=exif)

    with open_database(settings.catalog.database, AccessMode.WRITE) as db:
        run_scan(db, settings, [photos])
        image = catalog_files(db)["a.jpg"].image

    assert image.camera_make == "TestMake"
    assert image.camera_model == "Test Model"
    assert image.taken_at == "2026-05-01T12:34:56"
    assert image.exif is not None
    assert image.exif["Make"] == "TestMake"
    assert image.exif_error is None


def test_images_are_rehashed_when_hash_settings_change(
    make_settings: SettingsFactory, collection: Path
) -> None:
    settings = make_settings()
    trimming = make_settings(hashing={"perceptual": {"trim_borders": True}})
    with open_database(settings.catalog.database, AccessMode.WRITE) as db:
        run_scan(db, settings, [collection])
        assert catalog_files(db)["a.jpg"].image.perceptual_params == "v2"

        report = run_scan(db, trimming, [collection])
        again = run_scan(db, trimming, [collection])
        image = catalog_files(db)["a.jpg"].image

    assert report.count(ChangeKind.REHASH) == 4
    assert report.indexed == 4
    assert again.to_index == []
    assert image.perceptual_params == "v2;trim=14,0.35"


def test_images_hashed_before_versioning_are_rehashed(
    db: Database, settings: Settings, collection: Path
) -> None:
    run_scan(db, settings, [collection])
    with db.session() as session, session.begin():
        session.execute(
            update(Image).values(phash_mirror=None, dhash_mirror=None, perceptual_params=None)
        )

    report = run_scan(db, settings, [collection])

    assert report.count(ChangeKind.REHASH) == 4
    image = catalog_files(db)["a.jpg"].image
    assert image.phash_mirror is not None
    assert image.dhash_mirror is not None
    assert image.perceptual_params == "v2"


def test_undecodable_files_are_not_rehashed(db: Database, settings: Settings, photos: Path) -> None:
    (photos / "broken.jpg").write_bytes(b"not an image")
    for _ in range(MAX_ANALYSIS_ATTEMPTS):
        run_scan(db, settings, [photos])

    assert run_scan(db, settings, [photos]).to_index == []
