"""Imvera: local-first cataloging of large image collections."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("imvera")
except PackageNotFoundError:  # pragma: no cover - only when running from an unbuilt tree
    __version__ = "0+unknown"
