import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageOps
from typer.testing import CliRunner, Result

from imvera.cli import app

type PhotoFactory = Callable[..., Path]


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(
        "catalog:\n  database: catalog.db\n  workers: 2\nmetadata:\n  read_exif: false\n"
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


@pytest.fixture
def library(photos: Path, make_photo: PhotoFactory) -> Path:
    make_photo(photos / "a.jpg", seed=1)
    make_photo(photos / "b.png", seed=2)
    shutil.copy2(photos / "a.jpg", photos / "a-copy.jpg")
    return photos


def test_dry_run_scan_writes_nothing(
    invoke: Callable[..., Result], library: Path, tmp_path: Path
) -> None:
    result = invoke("scan", library, "--dry-run", "--format", "json")

    report = as_json(result)
    assert report["dry_run"] is True
    assert report["counts"]["new"] == 3
    assert not (tmp_path / "catalog.db").exists()


def test_scan_then_rescan(invoke: Callable[..., Result], library: Path, tmp_path: Path) -> None:
    first = as_json(invoke("scan", library, "--format", "json"))
    second = as_json(invoke("scan", library, "--format", "json"))

    assert first["counts"]["indexed"] == 3
    assert second["counts"]["indexed"] == 0
    assert second["counts"]["unchanged"] == 3
    assert (tmp_path / "catalog.db").exists()


def test_scan_uses_configured_roots(library: Path, config_file: Path) -> None:
    config_file.write_text(config_file.read_text() + f"scanner:\n  roots: ['{library}']\n")

    result = CliRunner().invoke(app, ["--config", str(config_file), "scan"])

    assert result.exit_code == 0, result.output
    assert "Indexed 3 files" in result.stdout


def test_scan_without_roots_is_an_error(invoke: Callable[..., Result]) -> None:
    result = invoke("scan", expect=1)

    assert "Nothing to scan" in result.stderr


def test_duplicates_find_and_list(invoke: Callable[..., Result], library: Path) -> None:
    invoke("scan", library)

    preview = as_json(invoke("duplicates", "find", "--dry-run", "--format", "json"))
    assert preview["dry_run"] is True
    assert "No stored duplicate groups" in invoke("duplicates", "list").stdout

    found = as_json(invoke("duplicates", "find", "--format", "json"))
    (group,) = found["exact"]
    assert [Path(m["path"]).name for m in group["members"] if m["is_keeper"]] == ["a.jpg"]

    listed = as_json(invoke("duplicates", "list", "--kind", "exact", "--format", "json"))
    assert [m["path"] for m in listed[0]["members"]] == [m["path"] for m in group["members"]]


def test_duplicates_find_reports_mirrored_copies(
    invoke: Callable[..., Result], photos: Path, make_photo: PhotoFactory
) -> None:
    make_photo(photos / "a.png", seed=1)
    with Image.open(photos / "a.png") as image:
        ImageOps.mirror(image).save(photos / "b-flipped.png")
    invoke("scan", photos)

    found = as_json(invoke("duplicates", "find", "--format", "json"))
    text = invoke("duplicates", "list").stdout

    (group,) = found["near"]
    assert [m["mirrored"] for m in group["members"]] == [False, True]
    assert found["outdated_hashes"] == 0
    assert "mirrored)" in text


def test_duplicates_find_reports_outdated_hashes(
    invoke: Callable[..., Result], library: Path, config_file: Path
) -> None:
    invoke("scan", library)
    config_file.write_text(
        config_file.read_text() + "hashing:\n  perceptual:\n    trim_borders: true\n"
    )

    found = as_json(invoke("duplicates", "find", "--dry-run", "--format", "json"))
    text = invoke("duplicates", "find", "--dry-run").stdout
    rescan = as_json(invoke("scan", library, "--format", "json"))

    assert found["outdated_hashes"] == 2
    assert found["near"] == []
    assert "2 images skipped" in text
    assert rescan["counts"]["rehash"] == 3
    assert as_json(invoke("duplicates", "find", "--format", "json"))["outdated_hashes"] == 0


def test_tags_round_trip(invoke: Callable[..., Result], library: Path) -> None:
    invoke("scan", library)
    photo = library / "a.jpg"

    dry = as_json(
        invoke(
            "tag", "add", photo, "-t", "character:Raiden Shogun", "--dry-run", "--format", "json"
        )
    )
    assert dry["dry_run"] is True
    assert "(no tags)" in invoke("tag", "list", photo).stdout

    invoke("tag", "add", photo, "-t", "character:Raiden Shogun", "-t", "event:Con 2026")
    # Tags belong to the content, so the identical copy has them too.
    listed = as_json(invoke("tag", "list", library / "a-copy.jpg", "--format", "json"))
    assert [t["tag"] for t in listed[0]["tags"]] == ["character:Raiden Shogun", "event:Con 2026"]

    invoke("tag", "remove", photo, "-t", "event:Con 2026")
    listed = as_json(invoke("tag", "list", photo, "--format", "json"))
    assert [t["tag"] for t in listed[0]["tags"]] == ["character:Raiden Shogun"]


def test_invalid_tag_is_reported(invoke: Callable[..., Result], library: Path) -> None:
    invoke("scan", library)

    result = invoke("tag", "add", library / "a.jpg", "-t", "nonamespace", expect=1)

    assert "needs a namespace" in result.stderr


def test_tagging_an_uncataloged_file_fails(invoke: Callable[..., Result], library: Path) -> None:
    invoke("scan", library)

    result = invoke("tag", "add", library / "nope.jpg", "-t", "a:b", expect=1)

    assert "Not in the catalog" in result.stderr


def test_info_and_stats(invoke: Callable[..., Result], library: Path) -> None:
    invoke("scan", library)

    info = as_json(invoke("info", library / "a.jpg", "--format", "json"))
    assert info[0]["image"]["width"] == 640
    assert [Path(c["path"]).name for c in info[0]["other_copies"]] == ["a-copy.jpg"]
    assert "sha256:" in invoke("info", library / "a.jpg").stdout

    missing = invoke("info", library / "a.jpg", library / "nope.jpg", expect=1)
    assert "nope.jpg: not in the catalog" in missing.stdout

    stats = as_json(invoke("stats", "--format", "json"))
    assert stats["files_present"] == 3
    assert stats["images"] == 2


def test_read_commands_need_a_catalog(invoke: Callable[..., Result]) -> None:
    result = invoke("stats", expect=1)

    assert "No catalog" in result.stderr


def test_init(invoke: Callable[..., Result], tmp_path: Path) -> None:
    assert as_json(invoke("init", "--dry-run", "--format", "json"))["action"] == "would create"
    assert not (tmp_path / "catalog.db").exists()

    assert as_json(invoke("init", "--format", "json"))["action"] == "created"
    assert as_json(invoke("init", "--format", "json"))["action"] == "up to date"


def test_config_show(invoke: Callable[..., Result], tmp_path: Path) -> None:
    shown = invoke("config", "show").stdout

    assert f"database: {tmp_path / 'catalog.db'}" in shown
    assert "read_exif: false" in shown


def test_bad_config_is_reported_cleanly(tmp_path: Path) -> None:
    config = tmp_path / "bad.yaml"
    config.write_text("catalog:\n  workers: many\n")

    result = CliRunner().invoke(app, ["--config", str(config), "stats"])

    assert result.exit_code == 1
    assert "Invalid configuration" in result.stderr


def test_version() -> None:
    result = CliRunner().invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.stdout.startswith("imvera ")


def test_manual_tags_survive_a_content_edit(
    invoke: Callable[..., Result], library: Path, make_photo: PhotoFactory
) -> None:
    invoke("scan", library)
    photo = library / "b.png"
    invoke("tag", "add", photo, "-t", "character:Raiden Shogun")

    make_photo(photo, seed=77)  # e.g. cropped or re-saved by an editor
    os.utime(photo, ns=(1, 2_000_000_000_000_000_000))
    report = as_json(invoke("scan", library, "--format", "json"))

    assert report["counts"]["content_changed"] == 1
    listed = as_json(invoke("tag", "list", photo, "--format", "json"))
    assert [t["tag"] for t in listed[0]["tags"]] == ["character:Raiden Shogun"]


@pytest.mark.parametrize(
    "args",
    [
        ("tag", "add", "some.jpg", "-t", "a:b"),
        ("tag", "remove", "some.jpg", "-t", "a:b"),
        ("duplicates", "find"),
        ("duplicates", "list"),
        ("info", "some.jpg"),
    ],
)
def test_commands_do_not_create_a_catalog(
    invoke: Callable[..., Result], tmp_path: Path, args: tuple[str, ...]
) -> None:
    result = invoke(*args, expect=1)

    assert "No catalog" in result.stderr
    assert not (tmp_path / "catalog.db").exists()


def test_failed_scan_does_not_create_a_catalog(
    invoke: Callable[..., Result], tmp_path: Path
) -> None:
    result = invoke("scan", tmp_path / "nope", expect=1)

    assert "not found" in result.stderr
    assert not (tmp_path / "catalog.db").exists()


def test_dry_runs_without_a_catalog(invoke: Callable[..., Result], tmp_path: Path) -> None:
    found = as_json(invoke("duplicates", "find", "--dry-run", "--format", "json"))

    assert found["exact"] == []
    assert not (tmp_path / "catalog.db").exists()
