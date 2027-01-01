import os
from pathlib import Path

import pytest

from imvera.config import ScannerSettings, load_settings
from imvera.scanner import WalkError, walk


def scanner_settings(**overrides: object) -> ScannerSettings:
    return load_settings(overrides={"scanner": overrides}).scanner


def touch(path: Path, content: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def found_paths(root: Path, settings: ScannerSettings) -> list[str]:
    return [os.path.relpath(found.path, root) for found in walk(root, settings)]


def test_finds_images_recursively_in_sorted_order(tmp_path: Path) -> None:
    for name in ["b.jpg", "a.JPEG", "sub/c.png", "sub/deeper/d.webp", "notes.txt", "raw.cr2"]:
        touch(tmp_path / name)

    assert found_paths(tmp_path, scanner_settings()) == [
        "a.JPEG",
        "b.jpg",
        "sub/c.png",
        "sub/deeper/d.webp",
    ]


def test_reports_size_and_mtime(tmp_path: Path) -> None:
    photo = touch(tmp_path / "a.jpg", b"12345")
    os.utime(photo, ns=(1_700_000_000_000_000_000, 1_700_000_000_123_456_789))

    (found,) = walk(tmp_path, scanner_settings())

    assert found.path == str(photo)
    assert found.size == 5
    assert found.mtime_ns == 1_700_000_000_123_456_789
    assert (found.device, found.inode) == (photo.stat().st_dev, photo.stat().st_ino)


def test_skips_hidden_entries_unless_enabled(tmp_path: Path) -> None:
    touch(tmp_path / ".hidden.jpg")
    touch(tmp_path / ".cache" / "a.jpg")
    touch(tmp_path / "visible.jpg")

    assert found_paths(tmp_path, scanner_settings()) == ["visible.jpg"]
    assert found_paths(tmp_path, scanner_settings(include_hidden=True)) == [
        ".cache/a.jpg",
        ".hidden.jpg",
        "visible.jpg",
    ]


def test_exclude_patterns_match_names_and_relative_paths(tmp_path: Path) -> None:
    touch(tmp_path / "@eaDir" / "thumb.jpg")
    touch(tmp_path / "drafts" / "a.jpg")
    touch(tmp_path / "keep" / "drafts" / "b.jpg")
    touch(tmp_path / "keep" / "c.tmp.jpg")
    touch(tmp_path / "keep" / "d.jpg")

    settings = scanner_settings(exclude=["@eaDir", "*.tmp.jpg", "drafts/*"])

    # "drafts/*" matches relative paths from the root, so only the top-level drafts goes.
    assert found_paths(tmp_path, settings) == ["keep/d.jpg", "keep/drafts/b.jpg"]


def test_symlinks_are_skipped_unless_followed(tmp_path: Path) -> None:
    root = tmp_path / "root"
    touch(root / "real.jpg")
    outside = touch(tmp_path / "outside" / "linked.jpg")
    (root / "file-link.jpg").symlink_to(outside)
    (root / "dir-link").symlink_to(outside.parent, target_is_directory=True)
    (root / "loop").symlink_to(root, target_is_directory=True)

    assert found_paths(root, scanner_settings()) == ["real.jpg"]
    assert found_paths(root, scanner_settings(follow_symlinks=True)) == [
        "dir-link/linked.jpg",
        "file-link.jpg",
        "real.jpg",
    ]


def test_a_single_file_can_be_a_root(tmp_path: Path) -> None:
    photo = touch(tmp_path / "a.jpg")
    touch(tmp_path / "notes.txt")

    assert [found.path for found in walk(photo, scanner_settings())] == [str(photo)]
    assert list(walk(tmp_path / "notes.txt", scanner_settings())) == []


def test_relative_roots_are_rejected() -> None:
    with pytest.raises(ValueError, match="absolute"):
        list(walk(Path("relative"), scanner_settings()))


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read any directory")
def test_unreadable_directories_are_reported_and_skipped(tmp_path: Path) -> None:
    touch(tmp_path / "ok.jpg")
    locked = tmp_path / "locked"
    touch(locked / "secret.jpg")
    locked.chmod(0)
    errors: list[WalkError] = []
    try:
        found = [f.path for f in walk(tmp_path, scanner_settings(), errors.append)]
    finally:
        locked.chmod(0o755)

    assert found == [str(tmp_path / "ok.jpg")]
    assert [error.path for error in errors] == [str(locked)]


def test_paths_that_are_not_utf8_are_reported(tmp_path: Path) -> None:
    bad_name = os.fsdecode(b"bad-\xff.jpg")
    try:
        (tmp_path / bad_name).write_bytes(b"x")
    except OSError, UnicodeEncodeError:
        pytest.skip("filesystem does not allow non-UTF-8 names")
    touch(tmp_path / "good.jpg")
    errors: list[WalkError] = []

    found = [Path(f.path).name for f in walk(tmp_path, scanner_settings(), errors.append)]

    assert found == ["good.jpg"]
    assert len(errors) == 1
    assert errors[0].message == "path is not valid UTF-8"


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read any directory")
def test_errors_for_non_utf8_paths_are_printable(tmp_path: Path) -> None:
    bad_dir = tmp_path / os.fsdecode(b"bad-\xff")
    try:
        bad_dir.mkdir()
    except OSError, UnicodeEncodeError:
        pytest.skip("filesystem does not allow non-UTF-8 names")
    bad_dir.chmod(0)
    errors: list[WalkError] = []
    try:
        list(walk(tmp_path, scanner_settings(), errors.append))
    finally:
        bad_dir.chmod(0o755)

    (error,) = errors
    error.path.encode("utf-8")  # must not raise
    assert error.path.endswith("bad-\ufffd")
