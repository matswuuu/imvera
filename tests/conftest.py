import random
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from imvera.config import Settings, deep_merge, load_settings
from imvera.storage import AccessMode, Database, open_database

type SettingsFactory = Callable[..., Settings]
type PhotoFactory = Callable[..., Path]


@pytest.fixture(autouse=True)
def _isolated_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never read the developer's real config or touch their catalog."""
    monkeypatch.delenv("IMVERA_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


@pytest.fixture
def exiftool_available() -> None:
    """Skip the test unless the exiftool binary is installed (it is inside `nix develop`)."""
    if shutil.which("exiftool") is None:
        pytest.skip("exiftool not installed")


@pytest.fixture
def make_settings(tmp_path: Path) -> SettingsFactory:
    """Settings with the catalog in tmp_path, two workers and EXIF off (unless overridden)."""

    def factory(**overrides: Any) -> Settings:
        base: dict[str, Any] = {
            "catalog": {"database": str(tmp_path / "catalog.db"), "workers": 2, "batch_size": 3},
            "metadata": {"read_exif": False},
        }
        return load_settings(overrides=deep_merge(base, overrides))

    return factory


@pytest.fixture
def settings(make_settings: SettingsFactory) -> Settings:
    return make_settings()


@pytest.fixture
def db(settings: Settings) -> Iterator[Database]:
    with open_database(settings.catalog.database, AccessMode.WRITE) as database:
        yield database


@pytest.fixture
def photos(tmp_path: Path) -> Path:
    directory = tmp_path / "photos"
    directory.mkdir()
    return directory


@pytest.fixture
def make_photo() -> PhotoFactory:
    """Write a textured, deterministic image (so perceptual hashes are meaningful)."""

    def factory(
        path: Path,
        seed: int = 0,
        size: tuple[int, int] = (640, 480),
        exif: Image.Exif | None = None,
        **save_options: Any,
    ) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        render(seed, size).save(path, exif=exif or Image.Exif(), **save_options)
        return path

    return factory


@pytest.fixture
def render_photo() -> Callable[..., Image.Image]:
    """The in-memory version of `make_photo`."""
    return render


def render(seed: int, size: tuple[int, int] = (640, 480)) -> Image.Image:
    rng = random.Random(seed)
    image = Image.new("RGB", size, tuple(rng.randrange(256) for _ in range(3)))
    draw = ImageDraw.Draw(image)
    width, height = size
    for _ in range(12):
        x0, y0 = rng.randrange(width), rng.randrange(height)
        x1 = min(width, x0 + rng.randrange(width // 8, width // 2))
        y1 = min(height, y0 + rng.randrange(height // 8, height // 2))
        color = tuple(rng.randrange(256) for _ in range(3))
        if rng.random() < 0.5:
            draw.rectangle((x0, y0, x1, y1), fill=color)
        else:
            draw.ellipse((x0, y0, x1, y1), fill=color)
    return image
