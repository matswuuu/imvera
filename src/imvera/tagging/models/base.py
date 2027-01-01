"""The interface every model implements: `load(config)` / `process(image)` / `unload()`.

Taggers, quality scorers and embedding models all implement `ImageModel`; they differ only
in their result type. Models that judge two images together (duplicate judges) implement
`PairModel`, the same lifecycle with a pair of images as input. Implementations import
heavy runtimes (onnxruntime, API clients, ...) inside `load`, never at module level, so the
catalog works without them.
"""

from abc import ABC, abstractmethod
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, ClassVar

from PIL import Image

from imvera.tagging.tags import TagName


class ImageModel[ResultT](ABC):
    name: ClassVar[str]
    """Stable identifier; recorded as the source of everything the model produces."""
    version: ClassVar[str]
    """Recorded with each result so outputs of different model versions can be told apart."""

    @abstractmethod
    def load(self, config: Mapping[str, Any]) -> None:
        """Load weights and allocate resources."""

    @abstractmethod
    def process(self, image: Image.Image) -> ResultT:
        """Run the model on one image. Only valid between `load` and `unload`."""

    @abstractmethod
    def unload(self) -> None:
        """Release everything `load` acquired."""


class PairModel[ResultT](ABC):
    """Like `ImageModel`, but `process` looks at two images together."""

    name: ClassVar[str]
    """Stable identifier; recorded as the source of everything the model produces."""
    version: ClassVar[str]
    """Recorded with each result so outputs of different model versions can be told apart."""

    @abstractmethod
    def load(self, config: Mapping[str, Any]) -> None:
        """Load weights or connect, and allocate resources."""

    @abstractmethod
    def process(self, pair: tuple[Image.Image, Image.Image]) -> ResultT:
        """Run the model on two images. Only valid between `load` and `unload`; may be
        called from several threads at once."""

    @abstractmethod
    def unload(self) -> None:
        """Release everything `load` acquired."""


@dataclass(frozen=True, slots=True)
class TagPrediction:
    tag: TagName
    confidence: float


type TaggingModel = ImageModel[list[TagPrediction]]


@contextmanager
def loaded[ModelT: ImageModel[Any] | PairModel[Any]](
    model: ModelT, config: Mapping[str, Any]
) -> Generator[ModelT]:
    """`with loaded(model, config) as m: ...` -- unloads even if processing fails."""
    model.load(config)
    try:
        yield model
    finally:
        model.unload()
