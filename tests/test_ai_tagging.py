import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Protocol

import pytest
import yaml
from PIL import Image
from typer.testing import CliRunner, Result

import imvera.cli.tags
from imvera.cli import app
from imvera.config import ConfigError, Settings, load_settings
from imvera.tagging import TagName
from imvera.tagging.ai_tagger import (
    OpenAIImageTagger,
    parse_tags,
    response_schema,
    user_prompt,
)
from imvera.tagging.ai_tagging import TagTarget, keep_tags
from imvera.tagging.models import ImageModel, TagPrediction
from imvera.tagging.models.openai_vision import (
    ModelAnswerError,
    ModelUnavailableError,
    VisionClient,
)

NAMESPACES = {"character": "who", "series": "from where", "general": "what"}
RAIDEN = TagName("character", "Raiden Shogun")
GENSHIN = TagName("series", "Genshin Impact")
KATANA = TagName("general", "katana")

# --- parsing the answer ----------------------------------------------------------------------


def test_parse_tags_keeps_configured_namespaces_best_first() -> None:
    answer = json.dumps(
        {
            "tags": [
                {"namespace": "general", "name": "katana", "confidence": 0.7},
                {"namespace": "Character", "name": " Raiden   Shogun ", "confidence": 0.95},
                {"namespace": "series", "name": "Genshin Impact", "confidence": "0.9"},
                {"namespace": "mood", "name": "calm", "confidence": 0.9},  # not configured
                {"namespace": "general", "name": "", "confidence": 0.9},  # no name
                {"namespace": "general", "name": "wig"},  # no confidence
                {"namespace": "general", "name": "katana", "confidence": 0.4},  # repeated
                "general:outdoor",  # not an object
            ]
        }
    )

    assert parse_tags(answer, NAMESPACES) == [
        TagPrediction(RAIDEN, 0.95),
        TagPrediction(GENSHIN, 0.9),
        TagPrediction(KATANA, 0.7),
    ]


def test_parse_tags_ignores_reasoning_and_fences_and_clamps_confidence() -> None:
    answer = (
        '<think>{"tags": []}</think>Sure!\n```json\n'
        '{"tags": [{"namespace": "general", "name": "katana", "confidence": 3}]}\n```'
    )

    assert parse_tags(answer, NAMESPACES) == [TagPrediction(KATANA, 1.0)]


def test_no_tags_is_an_answer() -> None:
    assert parse_tags('{"tags": []}', NAMESPACES) == []


@pytest.mark.parametrize("answer", ["", "I see a person.", '{"tags": "katana"}'])
def test_unusable_answers_are_errors(answer: str) -> None:
    with pytest.raises(ModelAnswerError):
        parse_tags(answer, NAMESPACES)


def test_prompt_and_schema_follow_the_config(settings: Settings) -> None:
    tagging = settings.tagging.model_copy(update={"namespaces": NAMESPACES, "max_tags": 7})

    prompt = user_prompt(tagging)
    schema = response_schema(tagging.namespaces)

    assert "- character: who\n- series: from where\n- general: what" in prompt
    assert "At most 7 tags" in prompt
    namespace = schema["properties"]["tags"]["items"]["properties"]["namespace"]
    assert namespace["enum"] == ["character", "series", "general"]


def test_keep_tags_applies_min_confidence_and_max_tags() -> None:
    target = TagTarget(1, "/x.jpg")
    predictions = [
        TagPrediction(KATANA, 0.6),
        TagPrediction(RAIDEN, 0.9),
        TagPrediction(GENSHIN, 0.3),
    ]

    kept = keep_tags(target, predictions, min_confidence=0.5, max_tags=1)

    assert kept.tags == [TagPrediction(RAIDEN, 0.9)]
    assert kept.dropped == 2


def test_tagger_sends_the_picture_with_the_prompt(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[dict[str, Any]] = []

    def ask(_client: VisionClient, **request: Any) -> str:
        asked.append(request)
        return '{"tags": [{"namespace": "character", "name": "Raiden Shogun", "confidence": 1}]}'

    monkeypatch.setattr(VisionClient, "ask", ask)
    connection = settings.deduplication.ai.model_copy(update={"model": "vision"})
    tagger = OpenAIImageTagger()
    tagger.load({"connection": connection.model_dump(), "tagging": settings.tagging.model_dump()})
    try:
        tags = tagger.process(Image.new("RGB", (8, 8)))
    finally:
        tagger.unload()

    assert tags == [TagPrediction(TagName("character", "Raiden Shogun"), 1.0)]
    (request,) = asked
    assert request["schema_name"] == "image_tags"
    assert len(request["images"]) == 1
    assert "character:" in request["prompt"]


# --- config --------------------------------------------------------------------------------


def test_namespaces_merge_and_null_drops_one() -> None:
    settings = load_settings(
        overrides={"tagging": {"namespaces": {"general": None, "event": "The convention"}}}
    )

    assert list(settings.tagging.namespaces) == ["character", "series", "event"]


@pytest.mark.parametrize(
    "namespaces",
    [
        {"character": None, "series": None, "general": None},
        {"Bad Namespace": "x"},
        {"event": "  "},
    ],
)
def test_invalid_namespaces(namespaces: dict[str, Any]) -> None:
    with pytest.raises(ConfigError):
        load_settings(overrides={"tagging": {"namespaces": namespaces}})


# --- the command ---------------------------------------------------------------------------

BIG, SMALL = (640, 480), (320, 240)

type Decide = Callable[[tuple[int, int]], list[TagPrediction] | Exception]


class FakeTagger(ImageModel[list[TagPrediction]]):
    """Decides by picture size, which identifies the test photos."""

    name: ClassVar[str] = "fake"
    version: ClassVar[str] = "1"

    def __init__(self, decide: Decide) -> None:
        self.decide = decide
        self.asked: list[tuple[int, int]] = []
        self.loaded_with: dict[str, Any] | None = None

    def load(self, config: Any) -> None:
        self.loaded_with = dict(config)

    def process(self, image: Image.Image) -> list[TagPrediction]:
        self.asked.append(image.size)
        result = self.decide(image.size)
        if isinstance(result, Exception):
            raise result
        return result

    def unload(self) -> None:
        pass


def big_is_raiden(size: tuple[int, int]) -> list[TagPrediction]:
    if size == BIG:
        return [TagPrediction(RAIDEN, 0.9), TagPrediction(KATANA, 0.3)]
    return []


class UseTagger(Protocol):
    def __call__(self, decide: Decide = ..., /) -> FakeTagger: ...


@pytest.fixture
def use_tagger(monkeypatch: pytest.MonkeyPatch) -> UseTagger:
    def install(decide: Decide = big_is_raiden, /) -> FakeTagger:
        tagger = FakeTagger(decide)
        monkeypatch.setattr(imvera.cli.tags, "OpenAIImageTagger", lambda: tagger)
        return tagger

    return install


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    return tmp_path / "config.yaml"


@pytest.fixture
def configure(config_file: Path) -> Callable[..., None]:
    """Catalog in tmp_path, EXIF off, a fake model, one request at a time."""

    def write(ai: dict[str, Any] | None = None, **tagging: Any) -> None:
        config: dict[str, Any] = {
            "catalog": {"database": "catalog.db", "workers": 2},
            "metadata": {"read_exif": False},
            "deduplication": {"ai": {"model": "fake-vision", "concurrency": 1, **(ai or {})}},
            "tagging": tagging,
        }
        config_file.write_text(yaml.safe_dump(config))

    write()
    return write


@pytest.fixture
def invoke(
    configure: Callable[..., None],  # noqa: ARG001 - writes the default config file
    config_file: Path,
) -> Callable[..., Result]:
    runner = CliRunner()

    def run(*args: str | Path, expect: int = 0) -> Result:
        result = runner.invoke(app, ["--config", str(config_file), *map(str, args)])
        assert result.exit_code == expect, result.output
        return result

    return run


@pytest.fixture
def library(
    invoke: Callable[..., Result], photos: Path, render_photo: Callable[..., Image.Image]
) -> Path:
    """Two different pictures (one with a copy in a subdirectory), scanned."""
    render_photo(1, BIG).save(photos / "big.jpg", quality=95)
    render_photo(2, SMALL).save(photos / "small.jpg", quality=95)
    (photos / "sub").mkdir()
    (photos / "sub" / "big-copy.jpg").write_bytes((photos / "big.jpg").read_bytes())
    invoke("scan", photos)
    return photos


def as_json(result: Result) -> Any:
    return json.loads(result.stdout)


def ai_report(result: Result) -> Any:
    """The report of the only method in the default order."""
    (report,) = as_json(result)
    assert report["method"] == "ai"
    return report


def listed_tags(invoke: Callable[..., Result], path: Path) -> list[tuple[str, str, float]]:
    (entry,) = as_json(invoke("tag", "list", path, "--format", "json"))
    return [(t["tag"], t["source"], t["confidence"]) for t in entry["tags"]]


def test_tag_stores_confident_tags_next_to_manual_ones(
    invoke: Callable[..., Result], library: Path, use_tagger: UseTagger
) -> None:
    invoke("tag", "add", library / "big.jpg", "-t", "character:Raiden Shogun")
    tagger = use_tagger()

    report = ai_report(invoke("tag", "--format", "json"))

    assert sorted(tagger.asked) == [SMALL, BIG]  # one request per picture, not per file
    assert tagger.loaded_with is not None
    assert tagger.loaded_with["connection"]["model"] == "fake-vision"
    assert report["pictures"] == 2
    assert {Path(t["path"]).name: t["dropped"] for t in report["tagged"]} == {
        "big.jpg": 1,  # katana, below min_confidence
        "small.jpg": 0,
    }
    # Manual and model tags coexist; the copy shares the tags of its content.
    assert listed_tags(invoke, library / "sub" / "big-copy.jpg") == [
        ("character:Raiden Shogun", "fake-vision", 0.9),
        ("character:Raiden Shogun", "manual", 1.0),
    ]
    assert listed_tags(invoke, library / "small.jpg") == []


def test_tagged_pictures_are_not_sent_again(
    invoke: Callable[..., Result], library: Path, use_tagger: UseTagger
) -> None:
    use_tagger()
    invoke("tag")

    again = use_tagger()
    result = invoke("tag")
    assert again.asked == []  # also the small picture, which got no tags
    assert "Pictures: 2 (2 tagged before)" in result.stdout

    retag = use_tagger(lambda _: [TagPrediction(GENSHIN, 0.8)])
    invoke("tag", "--retag", library / "big.jpg")
    assert retag.asked == [BIG]
    assert listed_tags(invoke, library / "big.jpg") == [
        ("series:Genshin Impact", "fake-vision", 0.8)  # replaced the model's earlier tags
    ]


def test_another_model_tags_again(
    invoke: Callable[..., Result],
    library: Path,
    use_tagger: UseTagger,
    configure: Callable[..., None],
) -> None:
    use_tagger()
    invoke("tag")
    configure(model="other-vision")

    other = use_tagger(lambda _: [TagPrediction(KATANA, 0.6)])
    invoke("tag", library / "big.jpg")

    assert other.asked == [BIG]
    assert [tag[:2] for tag in listed_tags(invoke, library / "big.jpg")] == [
        ("character:Raiden Shogun", "fake-vision"),
        ("general:katana", "other-vision"),
    ]


def test_paths_select_files_and_directories(
    invoke: Callable[..., Result], library: Path, use_tagger: UseTagger
) -> None:
    tagger = use_tagger()

    invoke("tag", library / "sub")
    assert tagger.asked == [BIG]

    result = invoke("tag", library / "nope.jpg", expect=1)
    assert "Not in the catalog" in result.output


@pytest.mark.usefixtures("library")
def test_dry_run_and_limit(invoke: Callable[..., Result], use_tagger: UseTagger) -> None:
    tagger = use_tagger()

    result = invoke("tag", "--dry-run")
    assert "Would tag 2 pictures." in result.stdout
    assert tagger.asked == []
    assert tagger.loaded_with is None

    report = ai_report(invoke("tag", "--limit", "1", "--format", "json"))
    assert len(tagger.asked) == 1
    assert report["pending"] == 1
    report = ai_report(invoke("tag", "--dry-run", "--format", "json"))
    assert (report["already_tagged"], report["pending"]) == (1, 1)


@pytest.mark.usefixtures("library")
def test_unusable_server_stops_the_run(
    invoke: Callable[..., Result], use_tagger: UseTagger
) -> None:
    answers: list[list[TagPrediction] | Exception] = [[], ModelUnavailableError("Cannot reach it")]
    use_tagger(lambda _: answers.pop(0))

    report = ai_report(invoke("tag", "--format", "json", expect=1))

    assert "Cannot reach" in report["stopped"]
    assert len(report["tagged"]) == 1
    again = use_tagger()
    invoke("tag")
    assert len(again.asked) == 1  # the first picture was recorded as tagged


@pytest.mark.usefixtures("library")
def test_failed_pictures_are_reported_and_asked_again(
    invoke: Callable[..., Result], use_tagger: UseTagger
) -> None:
    use_tagger(lambda _: ModelAnswerError("no JSON tags in the answer"))

    result = invoke("tag")

    assert "Tagged 0 pictures with 0 tags" in result.stdout
    assert "2 failed" in result.stdout
    assert "no JSON tags in the answer" in result.stdout
    again = use_tagger()
    invoke("tag")
    assert len(again.asked) == 2


@pytest.mark.usefixtures("library")
def test_tag_needs_a_model(invoke: Callable[..., Result], configure: Callable[..., None]) -> None:
    configure(ai={"model": ""})

    result = invoke("tag", expect=1)

    assert "tagging.model" in result.output


@pytest.mark.usefixtures("library")
def test_tagging_model_overrides_the_connection_model(
    invoke: Callable[..., Result], configure: Callable[..., None], use_tagger: UseTagger
) -> None:
    configure(ai={"model": ""}, model="tagging-vision")
    tagger = use_tagger()

    report = ai_report(invoke("tag", "--format", "json"))

    assert report["model"] == "tagging-vision"
    assert tagger.loaded_with is not None
    assert tagger.loaded_with["connection"]["model"] == "tagging-vision"
