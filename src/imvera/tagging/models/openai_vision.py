"""A vision model reached through an OpenAI-compatible Chat Completions API.

The same code talks to OpenAI's cloud API and to local servers that speak it (Ollama,
LM Studio, llama.cpp's llama-server, vLLM, ...); only `base_url`, `model` and perhaps an
API key differ. Models built on it (the duplicate judge, the image assessor) only supply
a prompt and read the JSON answer. The `openai` client is imported when a client is
created, never at module level.
"""

import base64
import io
import json
import os
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageOps

from imvera.config import AiDuplicateSettings
from imvera.errors import ImveraError

if TYPE_CHECKING:
    import openai

# Local servers ignore the key, but the client insists on sending one.
_NO_API_KEY = "no-key"
_THINKING = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class ModelAnswerError(ImveraError):
    """The model gave no usable answer to one request; other requests may still work."""


class ModelUnavailableError(ImveraError):
    """The server cannot be used at all (unreachable, credentials refused, unknown model)."""


class VisionClient:
    """Asks one vision model questions about pictures. Thread-safe: `ask` may run in
    several threads at once."""

    def __init__(self, settings: AiDuplicateSettings) -> None:
        import openai  # lazily: only AI checks need the API client

        if not settings.model:
            msg = (
                "No vision model configured: set deduplication.ai.model (and base_url) in "
                "the config file."
            )
            raise ImveraError(msg)
        self.settings = settings
        self._client: openai.OpenAI = openai.OpenAI(
            api_key=os.environ.get(settings.api_key_env) or _NO_API_KEY,
            base_url=settings.base_url,
            timeout=settings.timeout,
            max_retries=settings.max_retries,
        )

    def ask(
        self,
        *,
        system: str,
        prompt: str,
        images: Sequence[Image.Image],
        schema_name: str,
        schema: dict[str, Any],
    ) -> str:
        """The model's answer to `prompt` about `images`. Raises ModelAnswerError when this
        request failed, ModelUnavailableError when no request can succeed."""
        import openai  # already imported by __init__; this only binds the name

        settings = self.settings
        request = build_request(
            settings,
            system=system,
            prompt=prompt,
            images=images,
            schema_name=schema_name,
            schema=schema,
        )
        try:
            completion = self._client.chat.completions.create(**request)
        except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
            msg = (
                f"{settings.base_url} refused the request ({exc.status_code}): check the API "
                f"key in ${settings.api_key_env}. {_api_message(exc)}"
            )
            raise ModelUnavailableError(msg) from exc
        except openai.NotFoundError as exc:
            msg = (
                f"{settings.base_url} does not know model {settings.model!r} or has no chat "
                f"completions endpoint (404). {_api_message(exc)}"
            )
            raise ModelUnavailableError(msg) from exc
        except openai.APITimeoutError as exc:
            msg = f"no answer within {settings.timeout:g} s"
            raise ModelAnswerError(msg) from exc
        except openai.APIConnectionError as exc:
            msg = f"Cannot reach {settings.base_url}: {exc}"
            raise ModelUnavailableError(msg) from exc
        except openai.BadRequestError as exc:
            msg = (
                f"the server refused the request: {_api_message(exc)} (does the model accept "
                "images? If every request fails, try deduplication.ai.response_format: "
                "json_object or none)"
            )
            raise ModelAnswerError(msg) from exc
        except openai.APIStatusError as exc:
            msg = f"server error {exc.status_code}: {_api_message(exc)}"
            raise ModelAnswerError(msg) from exc
        except openai.OpenAIError as exc:
            raise ModelAnswerError(str(exc)) from exc

        if not completion.choices:
            msg = "the server returned no answer"
            raise ModelAnswerError(msg)
        message = completion.choices[0].message
        if message.refusal:
            msg = f"the model refused: {message.refusal}"
            raise ModelAnswerError(msg)
        return message.content or ""

    def close(self) -> None:
        self._client.close()


def build_request(
    settings: AiDuplicateSettings,
    *,
    system: str,
    prompt: str,
    images: Sequence[Image.Image],
    schema_name: str,
    schema: dict[str, Any],
) -> dict[str, Any]:
    """Keyword arguments for `chat.completions.create`: the prompt and the pictures."""
    parts = [
        {
            "type": "image_url",
            "image_url": {
                "url": encode_image(image, settings.max_image_size, settings.jpeg_quality),
                "detail": settings.image_detail,
            },
        }
        for image in images
    ]
    request: dict[str, Any] = {
        "model": settings.model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": [{"type": "text", "text": prompt}, *parts]},
        ],
    }
    if settings.temperature is not None:
        request["temperature"] = settings.temperature
    if settings.response_format == "json_schema":
        request["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": schema_name, "schema": schema, "strict": True},
        }
    elif settings.response_format == "json_object":
        request["response_format"] = {"type": "json_object"}
    return request


def encode_image(image: Image.Image, max_size: int, quality: int) -> str:
    """A JPEG data URL of `image`, scaled down to at most `max_size` pixels per side.
    Transparent areas become white."""
    if image.mode in {"RGBA", "LA", "PA"} or "transparency" in image.info:
        rgba = image.convert("RGBA")
        picture = Image.new("RGB", rgba.size, "white")
        picture.paste(rgba, mask=rgba.getchannel("A"))
    else:
        picture = image.convert("RGB")  # always a copy, so thumbnail() below is safe
    picture.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    picture.save(buffer, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def load_picture(path: str, max_size: int) -> Image.Image:
    """Decode a picture upright (EXIF orientation applied); JPEGs are decoded at a reduced
    scale when they are much larger than `max_size`."""
    with Image.open(path) as image:
        image.draft("RGB", (max_size, max_size))
        return ImageOps.exif_transpose(image)  # a loaded copy either way


def last_json_object(text: str | None, key: str) -> dict[str, Any]:
    """The last JSON object with `key` in a model's answer, ignoring any reasoning
    (`<think>...</think>`), prose or code fences around it."""
    if not text or not text.strip():
        msg = "the model gave an empty answer"
        raise ModelAnswerError(msg)
    cleaned = _THINKING.sub("", text)
    decoder = json.JSONDecoder()
    found: dict[str, Any] | None = None
    for start in (match.start() for match in re.finditer(r"\{", cleaned)):
        try:
            value, _ = decoder.raw_decode(cleaned, start)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and key in value:
            found = {str(k): item for k, item in value.items()}  # pyright: ignore[reportUnknownVariableType]
    if found is None:
        msg = f"no JSON {key} in the answer: {shorten(text)}"
        raise ModelAnswerError(msg)
    return found


def shorten(text: str, limit: int = 200) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _api_message(exc: openai.APIStatusError) -> str:
    body = exc.body
    if isinstance(body, dict):
        error = body.get("error", body)  # pyright: ignore[reportUnknownMemberType]
        if isinstance(error, dict) and error.get("message"):  # pyright: ignore[reportUnknownMemberType]
            return str(error["message"])  # pyright: ignore[reportUnknownArgumentType]
    return exc.message
