"""Model discovery through the `imvera.models` entry-point group.

A model is added by shipping a class that implements `ImageModel` and registering it, e.g.
in the providing package's pyproject.toml:

    [project.entry-points."imvera.models"]
    my-tagger = "my_package.tagger:MyTagger"

No core code changes are needed.
"""

from importlib.metadata import EntryPoint, entry_points
from typing import Any

from imvera.errors import ImveraError
from imvera.tagging.models.base import ImageModel

ENTRY_POINT_GROUP = "imvera.models"


class ModelNotFoundError(ImveraError):
    pass


def available_models() -> dict[str, EntryPoint]:
    return {entry.name: entry for entry in entry_points(group=ENTRY_POINT_GROUP)}


def load_model_class(name: str) -> type[ImageModel[Any]]:
    entry = available_models().get(name)
    if entry is None:
        msg = f"No model named {name!r} is installed (entry-point group {ENTRY_POINT_GROUP!r})"
        raise ModelNotFoundError(msg)
    loaded: object = entry.load()
    if not (isinstance(loaded, type) and issubclass(loaded, ImageModel)):
        msg = f"Entry point {name!r} ({entry.value}) is not an ImageModel subclass"
        raise ModelNotFoundError(msg)
    model_class: type[ImageModel[Any]] = loaded
    return model_class
