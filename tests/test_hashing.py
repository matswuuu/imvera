import hashlib
import io
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageOps

from imvera.config import load_settings
from imvera.hashing import (
    BorderTrim,
    PerceptualHashes,
    border_trim,
    hamming_distance,
    perceptual_hashes,
    perceptual_params,
    sha256_file,
    trim_borders,
)

type Render = Callable[..., Image.Image]

TRIM = BorderTrim(tolerance=14, max_fraction=0.35)


def hashes_of(
    image: Image.Image, fmt: str = "PNG", trim: BorderTrim | None = None, **options: object
) -> PerceptualHashes:
    """Hash `image` after a round trip through an encoded file, like a real scan."""
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **options)
    buffer.seek(0)
    with Image.open(buffer) as reopened:
        return perceptual_hashes(reopened, trim)


def textured(render_photo: Render, seed: int, size: tuple[int, int] = (800, 600)) -> Image.Image:
    """A rendered photo with pixel noise, so no edge of it is a plain colour (like a real
    photo; a plain background reaching the edge would be trimmed as border)."""
    noise = np.random.default_rng(seed).integers(-40, 41, size=(size[1], size[0], 1))
    pixels = np.asarray(render_photo(seed, size), dtype=np.int16) + noise
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def test_sha256_matches_hashlib_across_chunk_boundaries(tmp_path: Path) -> None:
    data = bytes(range(256)) * 1000
    path = tmp_path / "blob.bin"
    path.write_bytes(data)

    assert sha256_file(path, chunk_size=4096) == hashlib.sha256(data).hexdigest()
    assert sha256_file(path) == hashlib.sha256(data).hexdigest()


def test_sha256_of_an_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty"
    path.write_bytes(b"")

    assert sha256_file(path) == hashlib.sha256(b"").hexdigest()


def test_perceptual_hashes_are_64_bit_hex(render_photo: Render) -> None:
    hashes = hashes_of(render_photo(1))

    assert len(hashes.phash) == 16
    assert len(hashes.dhash) == 16
    int(hashes.phash, 16)
    int(hashes.dhash, 16)


def test_resized_and_recompressed_copies_stay_close(render_photo: Render) -> None:
    original = render_photo(7, (1200, 900))
    reference = hashes_of(original)
    copy = hashes_of(original.resize((600, 450)), "JPEG", quality=70)

    assert hamming_distance(reference.phash, copy.phash) <= 4
    assert hamming_distance(reference.dhash, copy.dhash) <= 6


def test_different_pictures_are_far_apart(render_photo: Render) -> None:
    a = hashes_of(render_photo(1))
    b = hashes_of(render_photo(2))

    assert hamming_distance(a.phash, b.phash) > 12


@pytest.mark.parametrize("fmt", ["JPEG", "TIFF", "PNG"])
def test_exif_orientation_is_applied_before_hashing(render_photo: Render, fmt: str) -> None:
    upright = render_photo(3, (400, 300))
    # Orientation 6 means "rotate 90 degrees clockwise to display", so a camera stores the
    # upright picture rotated counter-clockwise (PIL's ROTATE_90).
    stored = upright.transpose(Image.Transpose.ROTATE_90)
    exif = Image.Exif()
    exif[0x0112] = 6

    tagged = hashes_of(stored, fmt, exif=exif)
    plain = hashes_of(upright, fmt)
    untagged = hashes_of(stored, fmt)

    assert hamming_distance(tagged.phash, plain.phash) <= 4
    assert hamming_distance(untagged.phash, plain.phash) > 12


def test_hamming_distance() -> None:
    assert hamming_distance("0000000000000000", "0000000000000000") == 0
    assert hamming_distance("0000000000000000", "ffffffffffffffff") == 64
    assert hamming_distance("00000000000000f0", "0000000000000010") == 3


def test_formats_of_the_same_picture_hash_alike(render_photo: Render) -> None:
    picture = render_photo(11, (2000, 1500))
    reference = hashes_of(picture, "PNG")

    for fmt in ("JPEG", "TIFF", "WEBP"):
        other = hashes_of(picture, fmt)
        assert hamming_distance(reference.phash, other.phash) <= 2, fmt
        assert hamming_distance(reference.dhash, other.dhash) <= 4, fmt


def test_palette_images_can_be_hashed(render_photo: Render) -> None:
    picture = render_photo(12).convert("P", palette=Image.Palette.ADAPTIVE)

    hashes = hashes_of(picture, "GIF")

    assert len(hashes.phash) == 16


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_mirrored_copy_matches_the_mirror_hashes(render_photo: Render, seed: int) -> None:
    original = hashes_of(render_photo(seed, (800, 600)))
    mirrored = hashes_of(ImageOps.mirror(render_photo(seed, (800, 600))), "JPEG", quality=80)

    assert hamming_distance(original.phash, mirrored.phash) > 12
    assert hamming_distance(original.phash_mirror, mirrored.phash) <= 2
    assert hamming_distance(original.dhash_mirror, mirrored.dhash) <= 4
    assert hamming_distance(original.phash, mirrored.phash_mirror) <= 2


def frame(image: Image.Image) -> Image.Image:
    return ImageOps.expand(image, border=image.width // 16, fill="white")


def pad_to_square(image: Image.Image) -> Image.Image:
    side = max(image.size)
    return ImageOps.pad(image, (side, side), color="black")


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("edit", [frame, pad_to_square])
def test_trimmed_borders_let_framed_and_padded_copies_match(
    render_photo: Render, seed: int, edit: Callable[[Image.Image], Image.Image]
) -> None:
    original = textured(render_photo, seed)

    untrimmed = hamming_distance(hashes_of(original).phash, hashes_of(edit(original)).phash)
    reference = hashes_of(original, trim=TRIM)
    copy = hashes_of(edit(original), "JPEG", trim=TRIM, quality=85)

    assert untrimmed > 8
    assert hamming_distance(reference.phash, copy.phash) <= 4
    assert hamming_distance(reference.dhash, copy.dhash) <= 4


def test_trim_removes_a_frame_exactly() -> None:
    content = np.random.default_rng(1).integers(0, 256, size=(40, 60), dtype=np.uint8)
    framed = ImageOps.expand(Image.fromarray(content), border=(7, 3, 11, 5), fill=250)

    trimmed = trim_borders(framed, TRIM)

    assert np.array_equal(np.asarray(trimmed), content)


def test_trim_removes_a_frame_around_a_plain_background() -> None:
    """Columns of a plain area count as border once the frame's rows are trimmed."""
    content = np.full((40, 60), 90, dtype=np.uint8)
    content[15:25, 20:40] = np.random.default_rng(2).integers(0, 256, size=(10, 20))
    framed = ImageOps.expand(Image.fromarray(content), border=5, fill=255)

    assert trim_borders(framed, BorderTrim(14, 0.45)).size == (20, 10)


def test_trim_is_capped_per_side() -> None:
    plain = Image.new("L", (100, 200), 255)
    plain.paste(0, (45, 95, 55, 105))

    assert trim_borders(plain, TRIM).size == (100 - 2 * 35, 200 - 2 * 70)


def test_trim_keeps_pictures_without_borders() -> None:
    picture = Image.fromarray(np.random.default_rng(3).integers(0, 256, (30, 30), dtype=np.uint8))

    assert trim_borders(picture, TRIM) is picture


def test_pixels_under_transparency_do_not_change_the_hashes(render_photo: Render) -> None:
    def with_hidden_garbage(seed: int) -> Image.Image:
        image = render_photo(4, (400, 300)).convert("RGBA")
        garbage = np.random.default_rng(seed).integers(0, 256, size=(300, 200, 4), dtype=np.uint8)
        garbage[..., 3] = 0  # fully transparent
        image.paste(Image.fromarray(garbage, "RGBA"), (0, 0))
        return image

    assert hashes_of(with_hidden_garbage(1)) == hashes_of(with_hidden_garbage(2))


def test_transparency_is_flattened_onto_white(render_photo: Render) -> None:
    picture = render_photo(5, (400, 300))
    on_white = Image.new("RGB", (480, 360), "white")
    on_white.paste(picture, (40, 30))
    transparent = Image.new("RGBA", (480, 360), (0, 0, 0, 0))
    transparent.paste(picture, (40, 30))

    assert hashes_of(transparent) == hashes_of(on_white)


@pytest.mark.parametrize(
    ("mode", "fmt", "options"),
    [("P", "GIF", {"transparency": 0}), ("LA", "PNG", {}), ("L", "PNG", {"transparency": 0})],
)
def test_other_transparent_modes_can_be_hashed(
    render_photo: Render, mode: str, fmt: str, options: dict[str, object]
) -> None:
    hashes = hashes_of(render_photo(6).convert(mode), fmt, None, **options)

    assert len(hashes.phash_mirror) == 16


def test_perceptual_params_identify_the_settings() -> None:
    defaults = load_settings().hashing.perceptual
    trimming = defaults.model_copy(update={"trim_borders": True})

    assert border_trim(defaults) is None
    assert border_trim(trimming) == BorderTrim(defaults.border_tolerance, 0.35)
    assert perceptual_params(None) == "v2"
    assert perceptual_params(BorderTrim(14, 0.35)) == "v2;trim=14,0.35"
    assert perceptual_params(BorderTrim(14, 0.35)) != perceptual_params(BorderTrim(20, 0.35))
