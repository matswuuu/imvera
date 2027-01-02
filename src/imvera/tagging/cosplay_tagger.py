"""A local classifier that names the character a cosplayer is dressed as, for the `cosplay`
method of `imvera tag`.

The model is GwenRB/cosplay-characters, converted to ONNX by `tools/export_cosplay_model.py`,
which also stores the character names and the model's revision in the file. It runs on the
CPU through ONNX Runtime; no picture leaves the machine.

It answers with one of its characters for every picture, also for one it doesn't know or
somebody out of costume, so only confident answers are worth keeping.
"""

import json
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np
from PIL import Image

from imvera.config import CosplayTaggingSettings
from imvera.errors import ImveraError
from imvera.tagging.models.base import ImageModel, TagPrediction
from imvera.tagging.schema import COSPLAY_SOURCE
from imvera.tagging.tags import TagName

COSPLAY_NAMESPACE = "character"
_COSPLAY_VERSION = "1"
"""Bump when the picture is prepared differently: pictures are then tagged again."""
_CANDIDATES = 5


class CosplayTagger(ImageModel[list[TagPrediction]]):
    """`load` takes the `tagging.cosplay` settings as a mapping. `process` returns the most
    likely characters, best first; filtering by confidence is the caller's job. Thread-safe:
    `process` may run in several threads at once."""

    name: ClassVar[str] = COSPLAY_SOURCE
    version: ClassVar[str] = _COSPLAY_VERSION

    def __init__(self) -> None:
        self._session: Any = None
        self._tags: list[TagName] = []
        self._size = (0, 0)
        self._revision = ""

    @property
    def tagger_version(self) -> str:
        """The version recorded with each tag: of this code and of the loaded weights."""
        return f"{self.version}-{self._revision[:12]}"

    def load(self, config: Mapping[str, Any]) -> None:
        import onnxruntime  # type: ignore[import-untyped]

        path = CosplayTaggingSettings.model_validate(config).model
        if path is None or not path.is_file():
            where = f"{path} does not exist" if path else "tagging.cosplay.model is not set"
            msg = f"No cosplay model: {where}. See 'Cosplay tagging' in the README."
            raise ImveraError(msg)
        try:
            session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
            metadata = session.get_modelmeta().custom_metadata_map
            self._tags = [
                TagName.create(COSPLAY_NAMESPACE, label) for label in json.loads(metadata["labels"])
            ]
            self._revision = metadata["revision"]
            _, _, height, width = session.get_inputs()[0].shape
        # ONNX Runtime's errors share no base class below Exception.
        except Exception as exc:
            msg = (
                f"Cannot load the cosplay model {path}: {exc}. It must be made by "
                "tools/export_cosplay_model.py."
            )
            raise ImveraError(msg) from exc
        self._size = (width, height)
        self._session = session

    def process(self, image: Image.Image) -> list[TagPrediction]:
        if self._session is None:
            msg = "process() called before load()"
            raise RuntimeError(msg)
        (probabilities,) = self._session.run(None, {"pixels": to_pixels(image, self._size)})
        scores = probabilities[0]
        best = np.argsort(-scores)[:_CANDIDATES]
        return [TagPrediction(self._tags[i], min(1.0, float(scores[i]))) for i in best]

    def unload(self) -> None:
        self._session = None


def to_pixels(image: Image.Image, size: tuple[int, int]) -> np.ndarray[Any, np.dtype[np.float32]]:
    """The whole picture squashed to `size`, as in the model's training: a centre crop is
    less accurate. One RGB picture, channels first, values from 0 to 1."""
    resized = image.convert("RGB").resize(size, Image.Resampling.BICUBIC)
    pixels = np.asarray(resized, dtype=np.float32) / 255
    return pixels.transpose(2, 0, 1)[np.newaxis]
