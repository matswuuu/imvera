"""Interpret the EXIF tags Imvera catalogs."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

# Tags requested from ExifTool (with -n, so values are numeric where possible).
CATALOG_TAGS: tuple[str, ...] = (
    "DateTimeOriginal",
    "OffsetTimeOriginal",
    "CreateDate",
    "Make",
    "Model",
    "LensModel",
    "Orientation",
    "ISO",
    "FNumber",
    "ExposureTime",
    "FocalLength",
    "GPSLatitude",
    "GPSLongitude",
    "Rating",
)

_EXIF_DATETIME = re.compile(
    r"^(?P<date>\d{4}:\d{2}:\d{2})[ T](?P<time>\d{2}:\d{2}:\d{2})"
    r"(?P<fraction>\.\d+)?(?P<offset>Z|[+-]\d{2}:\d{2})?$"
)
_OFFSET = re.compile(r"^[+-]\d{2}:\d{2}$")


@dataclass(frozen=True, slots=True)
class ExifData:
    taken_at: str | None = None
    """ISO 8601. Local camera time; it has an offset only if the file records one."""
    camera_make: str | None = None
    camera_model: str | None = None
    lens_model: str | None = None
    tags: dict[str, Any] = field(default_factory=dict[str, Any])
    """The `CATALOG_TAGS` the file has, as ExifTool reported them."""


def parse_exif(tags: Mapping[str, Any]) -> ExifData:
    selected = {name: tags[name] for name in CATALOG_TAGS if name in tags}
    offset = _text(selected.get("OffsetTimeOriginal"))
    taken_at = parse_exif_datetime(selected.get("DateTimeOriginal"), offset) or parse_exif_datetime(
        selected.get("CreateDate"), None
    )
    return ExifData(
        taken_at=taken_at,
        camera_make=_text(selected.get("Make")),
        camera_model=_text(selected.get("Model")),
        lens_model=_text(selected.get("LensModel")),
        tags=selected,
    )


def parse_exif_datetime(value: object, offset: str | None) -> str | None:
    """Convert an EXIF "YYYY:MM:DD HH:MM:SS" timestamp to ISO 8601; None if invalid."""
    text = _text(value)
    match = _EXIF_DATETIME.match(text) if text else None
    if match is None:
        return None
    date = match["date"].replace(":", "-")
    iso = f"{date}T{match['time']}{match['fraction'] or ''}"
    tz = match["offset"] or (offset if offset and _OFFSET.match(offset) else None)
    if tz:
        iso += "+00:00" if tz == "Z" else tz
    try:
        datetime.fromisoformat(iso)  # rejects e.g. 0000:00:00 or month 13
    except ValueError:
        return None
    return iso


def _text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None
