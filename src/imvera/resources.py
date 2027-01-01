"""Locate data files that live at the repository root in a checkout and inside the wheel.

`migrations/` and `config/default.yaml` sit at the repo root (see AGENTS.md). Wheels ship
them under `imvera/_data/` (see `[tool.hatch.build.targets.wheel.force-include]`).
"""

from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent
_BUNDLED_DIR = _PACKAGE_DIR / "_data"
# src/imvera -> repository root when running from a source checkout.
_SOURCE_ROOT = _PACKAGE_DIR.parent.parent


def _locate(bundled: str, source: str) -> Path:
    for candidate in (_BUNDLED_DIR / bundled, _SOURCE_ROOT / source):
        if candidate.exists():
            return candidate
    msg = (
        f"Imvera data file not found: looked for {_BUNDLED_DIR / bundled} "
        f"and {_SOURCE_ROOT / source}"
    )
    raise FileNotFoundError(msg)


def migrations_dir() -> Path:
    """Directory holding the Alembic environment and revisions."""
    return _locate("migrations", "migrations")


def default_config_file() -> Path:
    """The YAML file that defines every setting's default value."""
    return _locate("default.yaml", "config/default.yaml")
