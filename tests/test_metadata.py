from collections.abc import Callable
from pathlib import Path

import pytest
from PIL import Image

from imvera.metadata import (
    CATALOG_TAGS,
    ExifTool,
    ExifToolError,
    parse_exif,
    parse_exif_datetime,
    read_image_properties,
)

type PhotoFactory = Callable[..., Path]


@pytest.mark.parametrize(
    ("value", "offset", "expected"),
    [
        ("2026:05:01 12:34:56", None, "2026-05-01T12:34:56"),
        ("2026:05:01 12:34:56", "+02:00", "2026-05-01T12:34:56+02:00"),
        ("2026:05:01 12:34:56.25", None, "2026-05-01T12:34:56.25"),
        ("2026:05:01 12:34:56-05:00", "+02:00", "2026-05-01T12:34:56-05:00"),
        ("2026:05:01 12:34:56Z", None, "2026-05-01T12:34:56+00:00"),
        ("2026:05:01 12:34:56", "garbage", "2026-05-01T12:34:56"),
        ("0000:00:00 00:00:00", None, None),
        ("2026:13:01 00:00:00", None, None),
        ("not a date", None, None),
        ("", None, None),
        (None, None, None),
    ],
)
def test_parse_exif_datetime(value: str | None, offset: str | None, expected: str | None) -> None:
    assert parse_exif_datetime(value, offset) == expected


def test_parse_exif_picks_catalog_fields() -> None:
    exif = parse_exif(
        {
            "DateTimeOriginal": "2026:05:01 12:34:56",
            "OffsetTimeOriginal": "+09:00",
            "Make": " Canon ",
            "Model": "EOS R5",
            "LensModel": "",
            "ISO": 400,
            "MakerNoteJunk": "ignored",
        }
    )

    assert exif.taken_at == "2026-05-01T12:34:56+09:00"
    assert exif.camera_make == "Canon"
    assert exif.camera_model == "EOS R5"
    assert exif.lens_model is None
    assert "MakerNoteJunk" not in exif.tags
    assert exif.tags["ISO"] == 400


def test_parse_exif_falls_back_to_create_date() -> None:
    assert parse_exif({"CreateDate": "2025:01:02 03:04:05"}).taken_at == "2025-01-02T03:04:05"


@pytest.mark.parametrize("fmt", ["JPEG", "TIFF", "PNG", "WEBP"])
@pytest.mark.parametrize(
    ("orientation", "expected"), [(None, (640, 480)), (1, (640, 480)), (6, (480, 640))]
)
def test_image_properties_report_displayed_size(
    tmp_path: Path,
    make_photo: PhotoFactory,
    fmt: str,
    orientation: int | None,
    expected: tuple[int, int],
) -> None:
    exif = Image.Exif()
    if orientation is not None:
        exif[0x0112] = orientation
    path = make_photo(tmp_path / f"a.{fmt.lower()}", exif=exif, format=fmt)

    with Image.open(path) as image:
        properties = read_image_properties(image)

    assert (properties.width, properties.height) == expected
    assert properties.orientation == orientation
    assert properties.format == fmt


def test_missing_exiftool_is_a_clear_error() -> None:
    with pytest.raises(ExifToolError, match="read_exif: false"):
        ExifTool("definitely-not-exiftool")


@pytest.mark.usefixtures("exiftool_available")
def test_exiftool_reads_tags_and_reports_per_file_errors(
    tmp_path: Path, make_photo: PhotoFactory
) -> None:
    exif = Image.Exif()
    exif[0x010F] = "TestMake"
    exif[0x0110] = "Test Model"
    exif[0x0112] = 6
    photo = make_photo(tmp_path / "with space ünïcode.jpg", exif=exif)
    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    text = tmp_path / "text.jpg"
    text.write_bytes(b"not an image")
    missing = tmp_path / "missing.jpg"

    results = ExifTool().read([photo, empty, text, missing], CATALOG_TAGS)

    assert results[photo]["Make"] == "TestMake"
    assert results[photo]["Model"] == "Test Model"
    assert results[photo]["Orientation"] == 6
    assert results[empty] == {"Error": "File is empty"}
    assert results[text] == {}  # ExifTool reads it as a text file: no tags, no error
    assert missing not in results


@pytest.mark.usefixtures("exiftool_available")
def test_exiftool_requires_absolute_paths() -> None:
    with pytest.raises(ValueError, match="absolute"):
        ExifTool().read([Path("relative.jpg")], CATALOG_TAGS)
