"""`imvera tag --method web`, against a local HTTP server standing in for Google."""

import base64
import io
import json
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest
import yaml
from PIL import Image
from typer.testing import CliRunner, Result

import imvera.cli.tags
import imvera.tagging.web_search
import imvera.tagging.web_tagging
from imvera.cli import app
from imvera.config import ConfigError, Settings, load_settings
from imvera.storage import utcnow
from imvera.tagging import TagName
from imvera.tagging.models import ImageModel, TagPrediction
from imvera.tagging.models.openai_vision import (
    ModelAnswerError,
    ModelUnavailableError,
    VisionClient,
)
from imvera.tagging.web_search import GoogleWebSearch, WebClues, parse_response
from imvera.tagging.web_tagger import clues_prompt

SOURCE = "google-web-detection"
RAIDEN = "character:Raiden Shogun"
FOUND: dict[str, Any] = {
    "responses": [
        {
            "webDetection": {
                "bestGuessLabels": [{"label": "raiden shogun cosplay", "languageCode": "en"}],
                "webEntities": [
                    {"entityId": "/m/1", "score": 1.44, "description": "Genshin Impact"},
                    {"entityId": "/m/2", "score": 0.5},  # Google leaves out unknown names
                ],
                "pagesWithMatchingImages": [
                    {
                        "url": "https://example.com/a",
                        "pageTitle": "<b>Raiden</b> Shogun &amp; Yae",
                        "fullMatchingImages": [{"url": "https://example.com/a.jpg"}],
                    },
                    {"url": "https://example.com/b"},
                ],
            }
        }
    ]
}
NOTHING: dict[str, Any] = {"responses": [{"webDetection": {}}]}
ANSWER = json.dumps(
    {
        "tags": [
            {"namespace": "character", "name": "Raiden Shogun", "confidence": 0.9},
            {"namespace": "series", "name": "Genshin Impact", "confidence": 0.3},
            {"namespace": "general", "name": "wig", "confidence": 0.9},  # not for the web
        ]
    }
)


class FakeGoogle:
    def __init__(self) -> None:
        self.status = 200
        self.answer: Any = FOUND
        self.requests: list[tuple[dict[str, str], Any]] = []


@pytest.fixture
def google(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeGoogle]:
    fake = FakeGoogle()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            fake.requests.append(
                ({k.lower(): v for k, v in self.headers.items()}, json.loads(body))
            )
            self.send_response(fake.status)
            self.end_headers()
            self.wfile.write(json.dumps(fake.answer).encode())

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - inherited name
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        monkeypatch.setattr(
            imvera.tagging.web_search, "ENDPOINT", f"http://127.0.0.1:{server.server_port}/"
        )
        monkeypatch.setenv("GOOGLE_VISION_API_KEY", "secret")
        yield fake
        server.shutdown()
        thread.join()


class FakeReader:
    """The language model."""

    def __init__(self) -> None:
        self.answer: str | Exception = ANSWER
        self.asked: list[dict[str, Any]] = []


@pytest.fixture
def reader(monkeypatch: pytest.MonkeyPatch) -> FakeReader:
    fake = FakeReader()

    def ask(_client: VisionClient, **request: Any) -> str:
        fake.asked.append(request)
        if isinstance(fake.answer, Exception):
            raise fake.answer
        return fake.answer

    monkeypatch.setattr(VisionClient, "ask", ask)
    return fake


# --- the search ------------------------------------------------------------------------------


def search(settings: Settings, image: Image.Image) -> WebClues:
    searcher = GoogleWebSearch()
    searcher.load(settings.tagging.web.model_dump())
    try:
        return searcher.process(image)
    finally:
        searcher.unload()


def test_search_uploads_a_small_jpeg_without_metadata(
    google: FakeGoogle, settings: Settings
) -> None:
    exif = Image.Exif()
    exif[0x010E] = "private description"
    buffer = io.BytesIO()
    Image.new("RGB", (3000, 1500), "red").save(buffer, "JPEG", exif=exif)
    picture = Image.open(buffer)
    assert picture.getexif()

    clues = search(settings, picture)

    ((headers, body),) = google.requests
    assert headers["x-goog-api-key"] == "secret"
    (request,) = body["requests"]
    assert request["features"][0]["type"] == "WEB_DETECTION"
    sent = Image.open(io.BytesIO(base64.b64decode(request["image"]["content"])))
    assert (sent.format, sent.size) == ("JPEG", (1024, 512))
    assert not sent.getexif()
    assert clues.labels == ["raiden shogun cosplay"]
    assert [(e.name, e.score) for e in clues.entities] == [("Genshin Impact", 1.44)]
    assert [(p.title, p.exact) for p in clues.pages] == [("Raiden Shogun & Yae", True), ("", False)]


@pytest.mark.parametrize(
    ("status", "message", "error"),
    [
        (400, "API key not valid. Please pass a valid API key.", ModelUnavailableError),
        (403, "Cloud Vision API has not been used in project 1", ModelUnavailableError),
        (429, "Quota exceeded", ModelUnavailableError),
        (400, "Bad image data.", ModelAnswerError),
        (503, "Try later", ModelAnswerError),
    ],
)
def test_http_errors(
    google: FakeGoogle, settings: Settings, status: int, message: str, error: type[Exception]
) -> None:
    google.status, google.answer = status, {"error": {"code": status, "message": message}}

    with pytest.raises(error, match=message):
        search(settings, Image.new("RGB", (8, 8)))
    assert len(google.requests) == 1  # never retried: searches are billed


def test_unreachable_server(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_VISION_API_KEY", "secret")
    monkeypatch.setattr(imvera.tagging.web_search, "ENDPOINT", "http://127.0.0.1:1/")

    with pytest.raises(ModelUnavailableError, match="Cannot reach"):
        search(settings, Image.new("RGB", (8, 8)))


@pytest.mark.parametrize(
    "content",
    [b"<html>", b'{"responses": []}', b'{"responses": [{"error": {"message": "Bad image"}}]}'],
)
def test_unusable_answers(content: bytes) -> None:
    with pytest.raises(ModelAnswerError):
        parse_response(content)


def test_prompt_carries_the_clues() -> None:
    prompt = clues_prompt(parse_response(json.dumps(FOUND).encode()), {"character": "who {x}"})

    assert "- character: who {x}" in prompt
    assert "Raiden Shogun & Yae" in prompt
    assert '{"tags": []}' in prompt


# --- the command -----------------------------------------------------------------------------


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    return tmp_path / "config.yaml"


@pytest.fixture
def configure(config_file: Path) -> Callable[..., None]:
    def write(order: tuple[str, ...] = ("ai",), **web: Any) -> None:
        config = {
            "catalog": {"database": "catalog.db", "workers": 2},
            "metadata": {"read_exif": False},
            "deduplication": {"ai": {"model": "reader", "concurrency": 1}},
            "tagging": {"order": list(order), "web": web},
        }
        config_file.write_text(yaml.safe_dump(config))

    write()
    return write


@pytest.fixture
def invoke(
    configure: Callable[..., None],  # noqa: ARG001 - writes the default config file
    config_file: Path,
) -> Callable[..., Result]:
    def run(*args: str | Path, expect: int = 0) -> Result:
        result = CliRunner().invoke(app, ["--config", str(config_file), *map(str, args)])
        assert result.exit_code == expect, result.output
        return result

    return run


@pytest.fixture
def library(invoke: Callable[..., Result], photos: Path, make_photo: Callable[..., Path]) -> Path:
    """Three pictures, scanned."""
    for seed in (1, 2, 3):
        make_photo(photos / f"{seed}.jpg", seed)
    invoke("scan", photos)
    return photos


def tag_web(invoke: Callable[..., Result], *args: str | Path, expect: int = 0) -> Any:
    result = invoke("tag", *args, "--method", "web", "--format", "json", expect=expect)
    (report,) = json.loads(result.stdout)
    return report


def tags_of(invoke: Callable[..., Result], path: Path) -> list[tuple[str, str]]:
    (entry,) = json.loads(invoke("tag", "list", path, "--format", "json").stdout)
    return [(tag["tag"], tag["source"]) for tag in entry["tags"]]


def test_tags_come_from_the_search_results(
    invoke: Callable[..., Result], library: Path, google: FakeGoogle, reader: FakeReader
) -> None:
    report = tag_web(invoke, library / "1.jpg")

    assert (report["searched"], report["searches_this_month"]) == (1, 1)
    assert tags_of(invoke, library / "1.jpg") == [(RAIDEN, SOURCE)]  # the series: low confidence
    (asked,) = reader.asked
    assert asked["images"] == []
    assert "raiden shogun cosplay" in asked["prompt"]

    tag_web(invoke, library / "1.jpg")
    assert (len(google.requests), len(reader.asked)) == (1, 1)


def test_retag_reads_the_stored_result_again(
    invoke: Callable[..., Result], library: Path, google: FakeGoogle, reader: FakeReader
) -> None:
    tag_web(invoke, library / "1.jpg")
    reader.answer = '{"tags": []}'

    tag_web(invoke, library / "1.jpg", "--retag")

    assert (len(google.requests), len(reader.asked)) == (1, 2)
    assert tags_of(invoke, library / "1.jpg") == []


def test_manual_character_tags_exempt_a_picture(
    invoke: Callable[..., Result], library: Path, google: FakeGoogle, reader: FakeReader
) -> None:
    invoke("tag", "add", library / "1.jpg", "-t", "character:Yae Miko")
    invoke("tag", "add", library / "2.jpg", "-t", "general:wig")

    report = tag_web(invoke)

    assert report["manually_tagged"] == 1
    assert len(google.requests) == len(reader.asked) == 2
    assert tags_of(invoke, library / "1.jpg") == [("character:Yae Miko", "manual")]
    assert tags_of(invoke, library / "2.jpg") == [(RAIDEN, SOURCE), ("general:wig", "manual")]


@pytest.mark.usefixtures("library")
def test_nothing_found_asks_no_model(
    invoke: Callable[..., Result], google: FakeGoogle, reader: FakeReader
) -> None:
    google.answer = NOTHING

    tag_web(invoke)
    report = tag_web(invoke)

    assert (len(google.requests), reader.asked) == (3, [])
    assert report["already_tagged"] == 3


@pytest.mark.usefixtures("library", "reader")
def test_limits(
    invoke: Callable[..., Result],
    configure: Callable[..., None],
    google: FakeGoogle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configure(monthly_limit=2)

    assert tag_web(invoke, "--dry-run")["searched"] == 2
    assert google.requests == []
    assert tag_web(invoke, "--limit", "1")["pending_searches"] == 2
    assert tag_web(invoke, "--limit", "0")["searches_this_month"] == 2
    assert tag_web(invoke)["searched"] == 0  # this month's searches are used up
    assert len(google.requests) == 2

    now = utcnow()
    next_month = now.replace(year=now.year + 1, month=1, day=1)
    monkeypatch.setattr(imvera.tagging.web_tagging, "utcnow", lambda: next_month)
    assert tag_web(invoke)["searches_this_month"] == 1


@pytest.mark.usefixtures("library", "reader")
def test_failed_searches_count_and_are_repeated(
    invoke: Callable[..., Result], google: FakeGoogle
) -> None:
    google.status, google.answer = 503, {"error": {"message": "Try later"}}
    report = tag_web(invoke)
    assert (len(report["failed"]), report["searches_this_month"]) == (3, 3)

    google.status, google.answer = 200, FOUND
    report = tag_web(invoke)
    assert (report["searched"], report["searches_this_month"]) == (3, 6)


@pytest.mark.usefixtures("library", "reader")
def test_refused_key_stops_the_run(invoke: Callable[..., Result], google: FakeGoogle) -> None:
    google.status, google.answer = 403, {"error": {"message": "API not enabled"}}

    report = tag_web(invoke, expect=1)

    assert "API not enabled" in report["stopped"][0]
    assert report["searches_this_month"] == 0


@pytest.mark.usefixtures("library")
def test_results_survive_an_unusable_model(
    invoke: Callable[..., Result], google: FakeGoogle, reader: FakeReader
) -> None:
    reader.answer = ModelUnavailableError("Cannot reach the model")
    report = tag_web(invoke, expect=1)
    assert (report["searched"], report["pending_tagging"]) == (3, 3)

    reader.answer = ANSWER
    result = invoke("tag", "--method", "web")
    assert "Searched 0 pictures; tagged 3 pictures with 3 tags, 0 failed" in result.stdout
    assert len(google.requests) == 3


@pytest.mark.usefixtures("library")
def test_needs_a_key_but_not_for_a_dry_run(
    invoke: Callable[..., Result], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GOOGLE_VISION_API_KEY", raising=False)

    assert (
        "Would upload 3 pictures to Google" in invoke("tag", "--method", "web", "--dry-run").stdout
    )
    assert "$GOOGLE_VISION_API_KEY" in invoke("tag", "--method", "web", expect=1).output


# --- tagging.order ---------------------------------------------------------------------------

GUESS = TagName("character", "Wrong Guess")
SERIES = TagName("series", "Some Series")
WIG = TagName("general", "wig")


class FakeTagger(ImageModel[list[TagPrediction]]):
    """The vision model: always gives the same tags."""

    name: ClassVar[str] = "fake"
    version: ClassVar[str] = "1"

    def __init__(self, *tags: TagName) -> None:
        self.tags = tags
        self.asked = 0

    def load(self, config: Any) -> None:
        pass

    def process(self, image: Image.Image) -> list[TagPrediction]:  # noqa: ARG002 - interface
        self.asked += 1
        return [TagPrediction(tag, 0.9) for tag in self.tags]

    def unload(self) -> None:
        pass


@pytest.fixture
def vision(monkeypatch: pytest.MonkeyPatch) -> Callable[..., FakeTagger]:
    def install(*tags: TagName) -> FakeTagger:
        tagger = FakeTagger(*tags)
        monkeypatch.setattr(imvera.cli.tags, "OpenAIImageTagger", lambda: tagger)
        return tagger

    return install


@pytest.mark.usefixtures("google", "reader")
def test_web_first_overrules_the_models_character(
    invoke: Callable[..., Result],
    configure: Callable[..., None],
    library: Path,
    vision: Callable[..., FakeTagger],
) -> None:
    vision(GUESS, WIG)
    picture = library / "1.jpg"
    invoke("tag", "--method", "ai")  # the guess is there before the web search is switched on
    configure(order=("web", "ai"))

    report = json.loads(invoke("tag", picture, "--format", "json").stdout)

    assert [result["method"] for result in report] == ["web", "ai"]
    assert tags_of(invoke, picture) == [(RAIDEN, SOURCE), (str(WIG), "reader")]
    everything = invoke("tag", "list", picture, "--all").stdout
    assert str(GUESS) in everything
    # Not searched yet: the model's character still counts.
    assert tags_of(invoke, library / "2.jpg") == [(str(GUESS), "reader"), (str(WIG), "reader")]

    configure(order=("ai", "web"))  # applies at once
    assert tags_of(invoke, picture) == [(str(GUESS), "reader"), (str(WIG), "reader")]


@pytest.mark.usefixtures("library", "reader")
def test_web_last_only_searches_what_the_model_left_open(
    invoke: Callable[..., Result],
    configure: Callable[..., None],
    google: FakeGoogle,
    vision: Callable[..., FakeTagger],
) -> None:
    configure(order=("ai", "web"))
    vision(GUESS, SERIES)
    invoke("tag")
    assert google.requests == []

    invoke("tag", "--method", "web", "--limit", "1")  # on its own it ignores the order
    assert len(google.requests) == 1


def test_without_a_character_the_next_method_searches(
    invoke: Callable[..., Result],
    configure: Callable[..., None],
    library: Path,
    google: FakeGoogle,
    reader: FakeReader,
    vision: Callable[..., FakeTagger],
) -> None:
    configure(order=("ai", "web"))
    vision(WIG)

    output = invoke("tag").stdout

    assert output.index("== ai") < output.index("== web")
    assert len(google.requests) == len(reader.asked) == 3
    assert tags_of(invoke, library / "1.jpg") == [(RAIDEN, SOURCE), (str(WIG), "reader")]


@pytest.mark.usefixtures("library", "reader")
def test_a_stopped_method_does_not_stop_the_next(
    invoke: Callable[..., Result],
    configure: Callable[..., None],
    google: FakeGoogle,
    vision: Callable[..., FakeTagger],
) -> None:
    configure(order=("web", "ai"))
    google.status, google.answer = 403, {"error": {"message": "API not enabled"}}
    tagger = vision(WIG)

    invoke("tag", expect=1)

    assert tagger.asked == 3


@pytest.mark.parametrize("order", [[], ["google"]])
def test_invalid_order(order: list[str]) -> None:
    with pytest.raises(ConfigError):
        load_settings(overrides={"tagging": {"order": order}})


def test_tag_group_help_and_unknown_method(invoke: Callable[..., Result]) -> None:
    assert "remove" in invoke("tag", "--help").stdout  # the subcommands, not `run`'s options
    assert "--retag" in invoke("tag", "run", "--help").stdout
    invoke("tag", "--method", "bing", expect=2)
