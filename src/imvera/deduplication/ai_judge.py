"""A vision model, reached through an OpenAI-compatible Chat Completions API, that tells
whether two pictures are the same photo.

The connection (OpenAI's cloud API or a local server such as Ollama, LM Studio, llama.cpp
or vLLM) is `imvera.tagging.models.openai_vision`'s; this module supplies the question and
reads the verdict. Nothing here runs unless a check does.
"""

import textwrap
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

from PIL import Image

from imvera.config import AiDuplicateSettings
from imvera.deduplication.schema import AiVerdict
from imvera.tagging.models.base import PairModel
from imvera.tagging.models.openai_vision import (
    ModelAnswerError,
    ModelUnavailableError,
    VisionClient,
    encode_image,
    last_json_object,
    shorten,
)

JUDGE_VERSION = "1"
"""Bump when the prompt or the answer format changes: stored verdicts of another version
are not reused."""

_MAX_REASON_LENGTH = 500

SYSTEM_PROMPT = (
    "You check a photo collection for duplicate pictures. You compare two images and "
    "answer with a JSON object only."
)
USER_PROMPT = textwrap.dedent(
    """\
    Are these two images the same photograph?

    - "same": both show the same photograph, taken at the same instant. One may be resized,
      re-compressed, cropped, rotated, mirrored, colour-graded, filtered or retouched, or
      have a watermark, text or border added.
    - "similar": the same person, scene or photo session, but another photograph: the pose,
      expression, gesture, framing, camera angle or moment differs, even slightly (burst
      shots, alternative takes).
    - "different": anything else.

    If the pose, expression or moment differs at all, the answer is "similar", not "same".

    Answer with a JSON object:
    {"verdict": "same" | "similar" | "different", "confidence": <number from 0 to 1>,
     "reason": "<one short sentence>"}"""
)
RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": [verdict.value for verdict in AiVerdict]},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "confidence", "reason"],
    "additionalProperties": False,
}

JudgeError = ModelAnswerError
"""The model gave no usable answer about one pair; other pairs may still work."""
JudgeUnavailableError = ModelUnavailableError
"""The server cannot be used at all (unreachable, credentials refused, unknown model)."""

__all__ = [
    "JUDGE_VERSION",
    "JudgeError",
    "JudgeUnavailableError",
    "OpenAIDuplicateJudge",
    "PairJudgement",
    "encode_image",
    "parse_judgement",
]


@dataclass(frozen=True, slots=True)
class PairJudgement:
    verdict: AiVerdict
    confidence: float
    """How sure the model says it is, 0 to 1."""
    reason: str


class OpenAIDuplicateJudge(PairModel[PairJudgement]):
    """Duplicate judge for any server speaking the OpenAI Chat Completions API.

    `load` takes the `deduplication.ai` settings (as a mapping). Thread-safe: `process`
    may run in several threads at once.
    """

    name: ClassVar[str] = "openai-compatible"
    version: ClassVar[str] = JUDGE_VERSION

    def __init__(self) -> None:
        self._client: VisionClient | None = None

    def load(self, config: Mapping[str, Any]) -> None:
        self._client = VisionClient(AiDuplicateSettings.model_validate(config))

    def process(self, pair: tuple[Image.Image, Image.Image]) -> PairJudgement:
        if self._client is None:
            msg = "process() called before load()"
            raise RuntimeError(msg)
        answer = self._client.ask(
            system=SYSTEM_PROMPT,
            prompt=USER_PROMPT,
            images=pair,
            schema_name="duplicate_verdict",
            schema=RESPONSE_SCHEMA,
        )
        return parse_judgement(answer)

    def unload(self) -> None:
        if self._client is not None:
            self._client.close()
        self._client = None


def parse_judgement(text: str | None) -> PairJudgement:
    """Read the verdict from the model's answer: the last JSON object with a `verdict`,
    ignoring any reasoning (`<think>...</think>`), prose or code fences around it."""
    found = last_json_object(text, "verdict")
    raw_verdict = str(found["verdict"]).strip().lower()
    try:
        verdict = AiVerdict(raw_verdict)
    except ValueError:
        msg = f"unknown verdict {raw_verdict!r} in the answer: {shorten(text or '')}"
        raise JudgeError(msg) from None
    confidence = _confidence(found.get("confidence"))
    if confidence is None:
        msg = f"no valid confidence in the answer: {shorten(text or '')}"
        raise JudgeError(msg)
    reason = " ".join(str(found.get("reason") or "").split())[:_MAX_REASON_LENGTH]
    return PairJudgement(verdict, confidence, reason)


def _confidence(value: object) -> float | None:
    """0-1; a percentage (1 < value <= 100) is scaled down."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip().removesuffix("%")
    try:
        number = float(value)  # type: ignore[arg-type]
    except TypeError, ValueError:
        return None
    if 1 < number <= 100:
        number /= 100
    return number if 0 <= number <= 1 else None
