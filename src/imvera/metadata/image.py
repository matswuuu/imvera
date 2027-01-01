"""Basic image properties read by Pillow from the file header (no pixel decoding)."""

from dataclasses import dataclass

from PIL import Image

ORIENTATION_TAG = 0x0112
# EXIF orientations 5-8 rotate by 90 degrees, so the displayed width and height swap.
_TRANSPOSED_ORIENTATIONS = frozenset({5, 6, 7, 8})
# Pillow's TIFF plugin already reports the displayed size (and rotates while loading).
_SIZE_ALREADY_ORIENTED = frozenset({"TIFF"})


@dataclass(frozen=True, slots=True)
class ImageProperties:
    format: str | None
    width: int
    """Displayed width: EXIF orientation applied."""
    height: int
    """Displayed height: EXIF orientation applied."""
    orientation: int | None
    """EXIF orientation (1-8), if the file has a valid one."""


def read_image_properties(image: Image.Image) -> ImageProperties:
    width, height = image.size
    raw_orientation = image.getexif().get(ORIENTATION_TAG)
    orientation = (
        raw_orientation if isinstance(raw_orientation, int) and 1 <= raw_orientation <= 8 else None
    )
    if orientation in _TRANSPOSED_ORIENTATIONS and image.format not in _SIZE_ALREADY_ORIENTED:
        width, height = height, width
    return ImageProperties(format=image.format, width=width, height=height, orientation=orientation)
