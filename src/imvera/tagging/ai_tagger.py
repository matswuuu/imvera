"""A vision model, reached through an OpenAI-compatible Chat Completions API, that tags one
picture with `namespace:name` tags from the configured namespaces. It is the `ai`
method of `imvera tag`.

The connection is `imvera.tagging.models.openai_vision`'s (OpenAI's cloud API or a local
server), configured in `deduplication.ai`; the namespaces and limits come from `tagging`.
Nothing here runs unless a tagging run does.
"""

import math
import textwrap
from collections.abc import Mapping
from typing import Any, ClassVar

from PIL import Image

from imvera.config import AiDuplicateSettings, TaggingSettings
from imvera.tagging.models.base import ImageModel, TagPrediction
from imvera.tagging.models.openai_vision import (
    ModelAnswerError,
    VisionClient,
    last_json_object,
    shorten,
)
from imvera.tagging.tags import InvalidTagError, TagName

TAGGER_VERSION = "1"
"""Bump when the prompt or the answer format changes: pictures tagged by another version
are tagged again."""

SYSTEM_PROMPT = (
    "You tag pictures in a photo collection, mostly cosplay photos, so they can be found by "
    "search. You look at one image and answer with a JSON object only."
)
_USER_PROMPT = textwrap.dedent(
    """\
    Tag this image. Use only these namespaces:
    {namespaces}

    - Tag only what you can see or recognise with reasonable certainty; leave out guesses.
      Leave out a namespace when nothing in the image belongs in it.
    - Write proper names (characters, series, brands) the official English way, properly
      capitalised. Write other tags as short lowercase English words or phrases.
    - "confidence": how sure you are that the tag is right, from 0 to 1.
    - At most {max_tags} tags, the most important first.

    Answer with a JSON object:
    {{"tags": [{{"namespace": "<one of the namespaces above>", "name": "<tag>",
                "confidence": <number from 0 to 1>}}]}}"""
)


class OpenAIImageTagger(ImageModel[list[TagPrediction]]):
    """Tagger for any server speaking the OpenAI Chat Completions API.

    `load` takes `{"connection": <deduplication.ai settings>, "tagging": <tagging
    settings>}` (as mappings). `process` returns the model's tags in the configured
    namespaces, most confident first; filtering by `min_confidence` and `max_tags` is the
    caller's job. Thread-safe: `process` may run in several threads at once.
    """

    name: ClassVar[str] = "openai-compatible-tagger"
    version: ClassVar[str] = TAGGER_VERSION

    def __init__(self) -> None:
        self._client: VisionClient | None = None
        self._settings: TaggingSettings | None = None

    def load(self, config: Mapping[str, Any]) -> None:
        self._settings = TaggingSettings.model_validate(config["tagging"])
        self._client = VisionClient(AiDuplicateSettings.model_validate(config["connection"]))

    def process(self, image: Image.Image) -> list[TagPrediction]:
        if self._client is None or self._settings is None:
            msg = "process() called before load()"
            raise RuntimeError(msg)
        answer = self._client.ask(
            system=SYSTEM_PROMPT,
            prompt=user_prompt(self._settings),
            images=[image],
            schema_name="image_tags",
            schema=response_schema(self._settings.namespaces),
        )
        return parse_tags(answer, self._settings.namespaces)

    def unload(self) -> None:
        if self._client is not None:
            self._client.close()
        self._client = None
        self._settings = None


def user_prompt(settings: TaggingSettings) -> str:
    namespaces = "\n".join(
        f"- {namespace}: {description}" for namespace, description in settings.namespaces.items()
    )
    return _USER_PROMPT.format(namespaces=namespaces, max_tags=settings.max_tags)


def response_schema(namespaces: Mapping[str, str]) -> dict[str, Any]:
    tag = {
        "type": "object",
        "properties": {
            "namespace": {"type": "string", "enum": list(namespaces)},
            "name": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": ["namespace", "name", "confidence"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"tags": {"type": "array", "items": tag}},
        "required": ["tags"],
        "additionalProperties": False,
    }


def parse_tags(text: str | None, namespaces: Mapping[str, str]) -> list[TagPrediction]:
    """Read the tags from the model's answer: the last JSON object with `tags`, ignoring
    any reasoning (`<think>...</think>`), prose or code fences around it.

    Entries outside `namespaces`, with an unusable name or without a confidence are left
    out; a tag named twice keeps its highest confidence. Most confident first."""
    found = last_json_object(text, "tags")
    entries: object = found["tags"]
    if not isinstance(entries, list):
        msg = f"'tags' is not a list in the answer: {shorten(text or '')}"
        raise ModelAnswerError(msg)
    best: dict[TagName, float] = {}
    for entry in entries:  # pyright: ignore[reportUnknownVariableType]
        prediction = _prediction(entry, namespaces)
        if prediction is not None:
            best[prediction.tag] = max(prediction.confidence, best.get(prediction.tag, 0.0))
    ranked = sorted(best.items(), key=lambda item: (-item[1], item[0]))
    return [TagPrediction(tag, confidence) for tag, confidence in ranked]


def _prediction(entry: object, namespaces: Mapping[str, str]) -> TagPrediction | None:
    if not isinstance(entry, dict):
        return None
    namespace, name = entry.get("namespace"), entry.get("name")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    if not isinstance(namespace, str) or not isinstance(name, str):
        return None
    confidence = _confidence(entry.get("confidence"))  # pyright: ignore[reportUnknownMemberType]
    if confidence is None:
        return None
    try:
        tag = TagName.create(namespace, name)
    except InvalidTagError:
        return None
    return TagPrediction(tag, confidence) if tag.namespace in namespaces else None


def _confidence(value: object) -> float | None:
    """A number from 0 to 1, clamped; None if it is no number at all."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except TypeError, ValueError:
        return None
    if math.isnan(number):
        return None
    return min(1.0, max(0.0, number))
