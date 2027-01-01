"""Per-file content analysis run by the indexer's worker threads. No database access here."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from imvera.hashing import BorderTrim, PerceptualHashes, perceptual_hashes
from imvera.metadata import (
    CATALOG_TAGS,
    ExifData,
    ExifTool,
    ExifToolError,
    ImageProperties,
    parse_exif,
    read_image_properties,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PixelAnalysis:
    properties: ImageProperties | None = None
    hashes: PerceptualHashes | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ContentAnalysis:
    """Results for the parts that were analyzed; None means the part was not run."""

    pixels: PixelAnalysis | None
    exif: ExifData | str | None
    """Parsed EXIF, or an error message."""


def analyze_pixels(path: str, trim: BorderTrim | None = None) -> PixelAnalysis:
    """Read dimensions and compute perceptual hashes with a single decode."""
    properties: ImageProperties | None = None
    try:
        with Image.open(path) as image:
            properties = read_image_properties(image)
            hashes = perceptual_hashes(image, trim)
    # Decoders for damaged files raise all sorts of exceptions (OSError, SyntaxError,
    # DecompressionBombError, struct.error, ...). Record the failure; never abort the scan.
    except Exception as exc:
        logger.debug("Cannot decode %s", path, exc_info=True)
        return PixelAnalysis(properties=properties, error=_describe(exc))
    return PixelAnalysis(properties=properties, hashes=hashes)


def read_exif_batch(exiftool: ExifTool, paths: Sequence[str]) -> dict[str, ExifData | str]:
    """EXIF for each path, or a per-file error message."""
    try:
        raw = exiftool.read([Path(path) for path in paths], CATALOG_TAGS)
    except ExifToolError as exc:
        logger.warning("ExifTool failed on a batch of %d files: %s", len(paths), exc)
        return dict.fromkeys(paths, str(exc))

    results: dict[str, ExifData | str] = {}
    for path in paths:
        tags = raw.get(Path(path))
        if tags is None:
            results[path] = "exiftool returned no metadata"
        elif "Error" in tags:
            results[path] = str(tags["Error"])
        else:
            results[path] = parse_exif(tags)
    return results


def _describe(exc: BaseException) -> str:
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__
