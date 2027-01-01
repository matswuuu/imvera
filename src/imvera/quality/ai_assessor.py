"""A vision model, reached through an OpenAI-compatible Chat Completions API, that looks at
one picture and says whether it carries a watermark, whether part of it is hidden, and how
good it is technically. `imvera duplicates rank` uses it to pick the copy to keep.

The connection is `imvera.tagging.models.openai_vision`'s (OpenAI's cloud API or a local
server), configured in `deduplication.ai`. Nothing here runs unless a ranking does.
"""

import textwrap
from collections.abc import Mapping
from typing import Any, ClassVar

from PIL import Image

from imvera.config import AiDuplicateSettings
from imvera.quality.ranking import Assessment
from imvera.tagging.models.base import ImageModel
from imvera.tagging.models.openai_vision import (
    ModelAnswerError,
    VisionClient,
    last_json_object,
    shorten,
)

ASSESSOR_VERSION = "1"
"""Bump when the prompt or the answer format changes: stored assessments of another
version are not reused."""

_MAX_REASON_LENGTH = 500

SYSTEM_PROMPT = (
    "You help pick the best copy of a photo among duplicates in a photo collection. You "
    "inspect one image and answer with a JSON object only."
)
USER_PROMPT = textwrap.dedent(
    """\
    Inspect this image.

    - "watermark": true if a watermark, logo, signature, username, website address or
      copyright notice is overlaid on the photo. Text that is part of the scene itself
      (signs, printing on clothes or props) does not count.
    - "obscured": true if part of the picture was deliberately hidden after it was taken:
      spoiler blur, pixelation or mosaic, black or coloured bars, or stickers, emoji or
      shapes placed over it. A plain border or frame does not count.
    - "quality": the technical image quality from 1 (very poor) to 10 (excellent): focus
      and sharpness, noise, compression artifacts, banding, blur from upscaling. Judge the
      image file, not the subject, pose, lighting choices or composition.

    Answer with a JSON object:
    {"watermark": true | false, "obscured": true | false, "quality": <integer from 1 to 10>,
     "reason": "<one short sentence>"}"""
)
RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "watermark": {"type": "boolean"},
        "obscured": {"type": "boolean"},
        "quality": {"type": "integer"},
        "reason": {"type": "string"},
    },
    "required": ["watermark", "obscured", "quality", "reason"],
    "additionalProperties": False,
}

_TRUE = {"true", "yes", "1"}
_FALSE = {"false", "no", "0", "none"}


class OpenAIImageAssessor(ImageModel[Assessment]):
    """Image assessor for any server speaking the OpenAI Chat Completions API.

    `load` takes the `deduplication.ai` settings (as a mapping). Thread-safe: `process`
    may run in several threads at once.
    """

    name: ClassVar[str] = "openai-compatible-assessor"
    version: ClassVar[str] = ASSESSOR_VERSION

    def __init__(self) -> None:
        self._client: VisionClient | None = None

    def load(self, config: Mapping[str, Any]) -> None:
        self._client = VisionClient(AiDuplicateSettings.model_validate(config))

    def process(self, image: Image.Image) -> Assessment:
        if self._client is None:
            msg = "process() called before load()"
            raise RuntimeError(msg)
        answer = self._client.ask(
            system=SYSTEM_PROMPT,
            prompt=USER_PROMPT,
            images=[image],
            schema_name="image_assessment",
            schema=RESPONSE_SCHEMA,
        )
        return parse_assessment(answer)

    def unload(self) -> None:
        if self._client is not None:
            self._client.close()
        self._client = None


def parse_assessment(text: str | None) -> Assessment:
    """Read the assessment from the model's answer: the last JSON object with a `quality`,
    ignoring any reasoning (`<think>...</think>`), prose or code fences around it."""
    found = last_json_object(text, "quality")
    watermark = _flag(found.get("watermark"))
    obscured = _flag(found.get("obscured"))
    quality = _quality(found.get("quality"))
    if watermark is None or obscured is None or quality is None:
        msg = f"incomplete assessment in the answer: {shorten(text or '')}"
        raise ModelAnswerError(msg)
    reason = " ".join(str(found.get("reason") or "").split())[:_MAX_REASON_LENGTH]
    return Assessment(watermark=watermark, obscured=obscured, quality=quality, reason=reason)


def _flag(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUE:
            return True
        if text in _FALSE:
            return False
    return None


def _quality(value: object) -> int | None:
    """An integer 1-10; a fractional score is rounded."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except TypeError, ValueError:
        return None
    rounded = round(number)
    return rounded if 1 <= rounded <= 10 else None
