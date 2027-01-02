"""Reverse image search through Google Cloud Vision's Web Detection.

`GoogleWebSearch` uploads one picture (re-encoded as a scaled-down JPEG, so without EXIF,
location or file name) and returns what Google found about it: a best guess, entities, and
pages showing the picture. Nothing here runs unless a web tagging run does.
"""

import http.client
import json
import os
import urllib.error
import urllib.request
from collections.abc import Mapping
from html import unescape
from re import sub
from typing import Any, ClassVar

from PIL import Image
from pydantic import BaseModel, Field, ValidationError

from imvera.config import WebTaggingSettings
from imvera.errors import ImveraError
from imvera.tagging.models.base import ImageModel
from imvera.tagging.models.openai_vision import (
    ModelAnswerError,
    ModelUnavailableError,
    encode_image,
    shorten,
)
from imvera.tagging.schema import WEB_SOURCE

ENDPOINT = "https://vision.googleapis.com/v1/images:annotate"
_JPEG_QUALITY = 85
_MAX_RESULTS = 15
# Key refused, API not enabled or no billing (401, 403); quota used up (429).
_UNUSABLE_STATUS = frozenset({401, 403, 429})


class WebEntity(BaseModel):
    name: str
    score: float
    """Google's relevance; not a probability, may exceed 1."""


class WebPage(BaseModel):
    title: str
    url: str
    exact: bool
    """The page shows this very picture, not only a part or an edited copy of it."""


class WebClues(BaseModel):
    """What the web says about a picture. Stored as JSON in `web_searches.clues`."""

    labels: list[str] = []
    entities: list[WebEntity] = []
    pages: list[WebPage] = []

    def __bool__(self) -> bool:
        return bool(self.labels or self.entities or self.pages)


class GoogleWebSearch(ImageModel[WebClues]):
    """`load` takes the `tagging.web` settings as a mapping. Thread-safe: `process` may run
    in several threads at once. It sends one request and never retries: each is billed."""

    name: ClassVar[str] = WEB_SOURCE
    version: ClassVar[str] = "1"

    def __init__(self) -> None:
        self._settings: WebTaggingSettings | None = None
        self._api_key = ""

    def load(self, config: Mapping[str, Any]) -> None:
        settings = WebTaggingSettings.model_validate(config)
        api_key = os.environ.get(settings.api_key_env, "").strip()
        if not api_key:
            msg = (
                f"No Google API key: set ${settings.api_key_env} to a Google Cloud API key of a "
                "project with the Cloud Vision API enabled."
            )
            raise ImveraError(msg)
        self._settings, self._api_key = settings, api_key

    def process(self, image: Image.Image) -> WebClues:
        if self._settings is None:
            msg = "process() called before load()"
            raise RuntimeError(msg)
        data_url = encode_image(image, self._settings.max_image_size, _JPEG_QUALITY)
        body = {
            "requests": [
                {
                    "image": {"content": data_url.partition(",")[2]},
                    "features": [{"type": "WEB_DETECTION", "maxResults": _MAX_RESULTS}],
                }
            ]
        }
        return parse_response(_post(body, self._api_key, self._settings.timeout))

    def unload(self) -> None:
        self._settings, self._api_key = None, ""


def _post(body: dict[str, Any], api_key: str, timeout: float) -> bytes:
    request = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "X-Goog-Api-Key": api_key},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - as above
            content: bytes = response.read()
            return content
    except urllib.error.HTTPError as exc:
        message = _error_message(exc)
        # An invalid key is a 400, like a picture Google cannot read.
        if exc.code in _UNUSABLE_STATUS or "api key" in message.lower():
            msg = f"Google refused the search ({exc.code}): {message}"
            raise ModelUnavailableError(msg) from exc
        msg = f"Google error {exc.code}: {message}"
        raise ModelAnswerError(msg) from exc
    except (OSError, http.client.HTTPException) as exc:
        reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
        if isinstance(exc, urllib.error.URLError) and not isinstance(reason, TimeoutError):
            msg = f"Cannot reach {ENDPOINT}: {reason}"
            raise ModelUnavailableError(msg) from exc
        # The picture was probably sent, so this search may be billed.
        msg = f"no answer from Google: {str(reason) or type(reason).__name__}"
        raise ModelAnswerError(msg) from exc


def _error_message(error: urllib.error.HTTPError) -> str:
    with error:
        text = error.read().decode(errors="replace")
    try:
        return shorten(str(json.loads(text)["error"]["message"]), 300)
    except ValueError, KeyError, TypeError:  # not Google's JSON, e.g. a proxy's error page
        return shorten(text) or error.reason


# Google's JSON, as far as it is used here. It leaves out empty fields, hence the defaults.


class _Label(BaseModel):
    label: str = ""


class _Entity(BaseModel):
    description: str = ""
    score: float = 0.0


class _Page(BaseModel):
    url: str = ""
    page_title: str = Field(default="", alias="pageTitle")
    full_matching_images: list[Any] = Field(default=[], alias="fullMatchingImages")


class _WebDetection(BaseModel):
    best_guess_labels: list[_Label] = Field(default=[], alias="bestGuessLabels")
    web_entities: list[_Entity] = Field(default=[], alias="webEntities")
    pages_with_matching_images: list[_Page] = Field(default=[], alias="pagesWithMatchingImages")


class _Status(BaseModel):
    message: str = ""


class _Annotation(BaseModel):
    web_detection: _WebDetection = Field(default=_WebDetection(), alias="webDetection")
    error: _Status | None = None


class _Response(BaseModel):
    responses: list[_Annotation] = []


def parse_response(content: bytes) -> WebClues:
    """The clues in the answer to a one-picture request; empty when Google found nothing."""
    try:
        responses = _Response.model_validate_json(content).responses
    except ValidationError as exc:
        msg = f"unexpected answer from Google: {shorten(content.decode(errors='replace'))}"
        raise ModelAnswerError(msg) from exc
    if not responses:
        msg = "Google returned no result for the picture"
        raise ModelAnswerError(msg)
    (annotation, *_) = responses
    if annotation.error is not None:
        msg = f"Google could not search for the picture: {annotation.error.message}"
        raise ModelAnswerError(msg)
    found = annotation.web_detection
    return WebClues(
        labels=[item.label for item in found.best_guess_labels if item.label],
        entities=[
            WebEntity(name=item.description, score=item.score)
            for item in found.web_entities
            if item.description
        ],
        pages=[
            WebPage(
                title=_plain(page.page_title), url=page.url, exact=bool(page.full_matching_images)
            )
            for page in found.pages_with_matching_images
        ],
    )


def _plain(title: str) -> str:
    """Page titles come with <b> around matched words and HTML entities."""
    return " ".join(unescape(sub(r"</?b>", "", title)).split())
