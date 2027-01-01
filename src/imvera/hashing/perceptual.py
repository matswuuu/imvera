"""64-bit perceptual hashes (pHash and dHash) for near-duplicate detection.

Each image gets four hashes: pHash and dHash of the picture as displayed, and of its mirror
image. A mirrored copy is as far from the original as an unrelated picture (about 32 of 64
bits), but close to the original's mirror hashes, so storing them makes mirrored copies
findable without hashing anything twice at search time.

Before hashing, the EXIF orientation is applied, transparency is composited onto white (the
pixels under a transparent area are arbitrary and differ between encoders) and, optionally,
plain-coloured borders are trimmed (a framed or padded copy otherwise loses its match).
"""

from dataclasses import dataclass

import imagehash
import numpy as np
from PIL import Image

from imvera.config import PerceptualHashSettings

HASH_BITS = 64
ORIENTATION_TAG = 0x0112
PERCEPTUAL_VERSION = 2
"""Bump whenever a change to this module changes the hashes it computes. Images hashed by
another version (or with other settings, see `perceptual_params`) are re-hashed by the
next scan and left out of near-duplicate detection until then. 1 was the unversioned
original: no mirror hashes, transparency not flattened."""
_HASH_SIZE = 8  # 8x8 bits
# The hashes look at 32x32 (pHash) or 9x8 (dHash) pixels. Every image is first shrunk to at
# most this size (in place, so the full-resolution pixels are freed right away), and JPEGs
# are decoded directly at a reduced scale. This keeps memory near one decoded frame.
_WORKING_SIZE = (512, 512)
_RESIZABLE_MODES = frozenset({"L", "LA", "RGB", "RGBA", "RGBX", "RGBa", "La", "I", "F"})
_BACKGROUND = (255, 255, 255, 255)


@dataclass(frozen=True, slots=True)
class BorderTrim:
    tolerance: int
    """A row or column is border when its brightest and darkest pixels differ by at most
    this much (0-255)."""
    max_fraction: float
    """At most this fraction of the height or width is trimmed from any one side."""


@dataclass(frozen=True, slots=True)
class PerceptualHashes:
    phash: str
    """16 hex digits."""
    dhash: str
    """16 hex digits."""
    phash_mirror: str
    """pHash of the picture flipped left to right."""
    dhash_mirror: str
    """dHash of the picture flipped left to right."""


def border_trim(settings: PerceptualHashSettings) -> BorderTrim | None:
    """The border trimming `settings` ask for, or None when it is off."""
    if not settings.trim_borders:
        return None
    return BorderTrim(settings.border_tolerance, settings.max_border_fraction)


def perceptual_params(trim: BorderTrim | None) -> str:
    """Identifies how hashes were computed. Hashes are comparable only when it is equal."""
    params = f"v{PERCEPTUAL_VERSION}"
    if trim is not None:
        params += f";trim={trim.tolerance},{trim.max_fraction:g}"
    return params


def perceptual_hashes(image: Image.Image, trim: BorderTrim | None = None) -> PerceptualHashes:
    """Hash `image` as it is displayed, i.e. with its EXIF orientation applied.

    Decodes and shrinks `image` in place. Call it on a freshly opened image, before
    anything else loads it, so JPEGs can use the fast reduced-scale decode.
    """
    image.draft("RGB", _WORKING_SIZE)
    # Read the orientation only after loading: Pillow's TIFF loader applies it itself and
    # then drops the tag, while other formats keep it for us to apply.
    image.load()
    transpose = _ORIENTATION_TRANSPOSE.get(image.getexif().get(ORIENTATION_TAG, 1))
    if image.has_transparency_data:
        working = image if image.mode == "RGBA" else image.convert("RGBA")
    elif image.mode in _RESIZABLE_MODES:
        working = image
    else:
        working = image.convert("RGB")
    working.thumbnail(_WORKING_SIZE)
    if working.mode == "RGBA":
        background = Image.new("RGBA", working.size, _BACKGROUND)
        working = Image.alpha_composite(background, working)
    gray = working.convert("L")
    if transpose is not None:
        gray = gray.transpose(transpose)
    if trim is not None:
        gray = trim_borders(gray, trim)
    mirror = gray.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return PerceptualHashes(
        phash=str(imagehash.phash(gray, hash_size=_HASH_SIZE)),
        dhash=str(imagehash.dhash(gray, hash_size=_HASH_SIZE)),
        phash_mirror=str(imagehash.phash(mirror, hash_size=_HASH_SIZE)),
        dhash_mirror=str(imagehash.dhash(mirror, hash_size=_HASH_SIZE)),
    )


def trim_borders(gray: Image.Image, trim: BorderTrim) -> Image.Image:
    """`gray` (mode L) without the plain-coloured rows and columns along its edges.

    Each side loses at most `trim.max_fraction` of the height or width. A plain area of
    the picture itself (an overexposed sky, a seamless studio backdrop) that reaches the
    edge looks exactly like a border and is trimmed as well; the limit bounds the damage.
    """
    pixels = np.asarray(gray, dtype=np.int16)
    height, width = pixels.shape
    row_limit = int(height * trim.max_fraction)
    col_limit = int(width * trim.max_fraction)
    top = bottom = left = right = 0
    # Rows and columns are judged only over the part not trimmed yet, alternately, until
    # nothing changes: in a framed picture the columns of a plain area only become flat
    # once the frame's top and bottom rows are gone.
    while True:
        area = pixels[top : height - bottom, left : width - right]
        flat_rows = (area.max(axis=1) - area.min(axis=1)) <= trim.tolerance
        new_top = top + _leading_true(flat_rows, row_limit - top)
        new_bottom = bottom + _leading_true(flat_rows[::-1], row_limit - bottom)
        area = pixels[new_top : height - new_bottom, left : width - right]
        flat_cols = (area.max(axis=0) - area.min(axis=0)) <= trim.tolerance
        new_left = left + _leading_true(flat_cols, col_limit - left)
        new_right = right + _leading_true(flat_cols[::-1], col_limit - right)
        if (new_top, new_bottom, new_left, new_right) == (top, bottom, left, right):
            break
        top, bottom, left, right = new_top, new_bottom, new_left, new_right
    if not (top or bottom or left or right):
        return gray
    return gray.crop((left, top, width - right, height - bottom))


def _leading_true(flags: np.ndarray[tuple[int], np.dtype[np.bool_]], limit: int) -> int:
    """How many of the first `limit` flags are True before the first False."""
    head = flags[:limit]
    return len(head) if head.all() else int(np.argmin(head))


# Same mapping as PIL.ImageOps.exif_transpose.
_ORIENTATION_TRANSPOSE: dict[object, Image.Transpose] = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def hash_to_int(value: str) -> int:
    return int(value, 16)


def hamming_distance(a: str, b: str) -> int:
    """Number of differing bits between two hex-encoded hashes."""
    return (hash_to_int(a) ^ hash_to_int(b)).bit_count()
