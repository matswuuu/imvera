"""Best-copy ranking: which copy of a duplicate group stays, by `deduplication.keeper.order`,
and `imvera duplicates rank`, which asks a vision model about each picture. No real model
runs: a fake assessor stands in for it."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Protocol

import pytest
import yaml
from PIL import Image
from typer.testing import CliRunner, Result

import imvera.cli.duplicates
from imvera.cli import app
from imvera.config import ConfigError, KeeperCriterion, load_settings
from imvera.deduplication import DuplicateKind, Group, GroupMember, suggested_keeper
from imvera.quality import Assessment, KeeperRanking
from imvera.quality.ai_assessor import parse_assessment
from imvera.tagging.models import ImageModel
from imvera.tagging.models.openai_vision import ModelAnswerError, ModelUnavailableError

# --- ranking ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Copy:
    image_id: int
    pixels: int = 1000
    size_bytes: int = 100


CLEAN = Assessment(watermark=False, obscured=False, quality=7)
MARKED = Assessment(watermark=True, obscured=False, quality=9)
HIDDEN = Assessment(watermark=False, obscured=True, quality=9)

DEFAULT_ORDER: tuple[KeeperCriterion, ...] = (
    "no_watermark",
    "no_spoiler",
    "quality",
    "resolution",
    "file_size",
)


def ranking(
    assessments: dict[int, Assessment],
    order: tuple[KeeperCriterion, ...] = DEFAULT_ORDER,
    tolerance: int = 0,
) -> KeeperRanking:
    return KeeperRanking(order, tolerance, assessments)


def ids(copies: list[Copy]) -> list[int]:
    return [copy.image_id for copy in copies]


def test_default_order_matches_the_config() -> None:
    settings = load_settings().deduplication.keeper
    assert settings.order == DEFAULT_ORDER
    assert settings.quality_tolerance == 1


def test_a_clean_copy_beats_a_larger_watermarked_or_obscured_one() -> None:
    marked = Copy(1, pixels=4000, size_bytes=900)
    hidden = Copy(2, pixels=4000, size_bytes=800)
    clean = Copy(3, pixels=1000, size_bytes=100)
    rank = ranking({1: MARKED, 2: HIDDEN, 3: CLEAN})

    assert ids(rank.rank([marked, hidden, clean])) == [3, 2, 1]
    assert rank.deciding_criteria([marked, hidden, clean]) == ["no_watermark", "no_spoiler"]


def test_the_configured_order_decides() -> None:
    marked = Copy(1, pixels=4000)
    clean = Copy(2, pixels=1000)
    assessments = {1: MARKED, 2: CLEAN}

    assert ids(ranking(assessments, ("resolution", "no_watermark")).rank([clean, marked])) == [
        1,
        2,
    ]
    assert ids(ranking(assessments, ("no_watermark", "resolution")).rank([marked, clean])) == [
        2,
        1,
    ]


def test_quality_within_the_tolerance_ties() -> None:
    sharp = Copy(1, pixels=1000)
    large = Copy(2, pixels=4000)
    assessments = {
        1: Assessment(watermark=False, obscured=False, quality=8),
        2: Assessment(watermark=False, obscured=False, quality=7),
    }

    assert ids(ranking(assessments, tolerance=0).rank([large, sharp]))[0] == 1
    tied = ranking(assessments, tolerance=1)
    assert ids(tied.rank([sharp, large]))[0] == 2
    assert tied.deciding_criteria([sharp, large]) == ["resolution"]


def test_file_size_prefers_the_larger_file() -> None:
    small = Copy(1, size_bytes=100)
    heavy = Copy(2, size_bytes=900)

    assert ids(ranking({}, ("file_size",)).rank([small, heavy])) == [2, 1]


def test_ai_criteria_are_skipped_until_every_candidate_is_assessed() -> None:
    marked = Copy(1, pixels=4000)
    unknown = Copy(2, pixels=1000)
    rank = ranking({1: MARKED})

    # A picture nobody looked at is not preferred for lack of a known watermark.
    assert ids(rank.rank([unknown, marked])) == [1, 2]
    assert rank.deciding_criteria([unknown, marked]) == ["resolution"]


def test_a_criterion_that_flags_every_candidate_tells_nothing_apart() -> None:
    small = Copy(1, pixels=1000)
    large = Copy(2, pixels=4000)

    assert ids(ranking({1: MARKED, 2: MARKED}).rank([small, large])) == [2, 1]


def test_ties_keep_the_callers_order() -> None:
    copies = [Copy(3), Copy(1), Copy(2)]
    rank = ranking({})

    assert ids(rank.rank(copies)) == [3, 1, 2]
    assert rank.deciding_criteria(copies) == []


def test_keeper_order_is_unique_per_config() -> None:
    settings = load_settings(
        overrides={"deduplication": {"keeper": {"order": ["quality", "quality", "file_size"]}}}
    )
    assert settings.deduplication.keeper.order == ("quality", "file_size")
    with pytest.raises(ConfigError):
        load_settings(overrides={"deduplication": {"keeper": {"order": ["sharpness"]}}})


def member(file_id: int, **fields: Any) -> GroupMember:
    values: dict[str, Any] = {
        "file_id": file_id,
        "image_id": file_id,
        "path": f"/p/{file_id}.jpg",
        "size_bytes": 100,
        "sha256": f"{file_id:064x}",
        "device": 1,
        "inode": file_id,
        "width": 100,
        "height": 100,
    }
    return GroupMember(**(values | fields))


def test_suggested_keeper_follows_the_ranking() -> None:
    near = Group(DuplicateKind.NEAR, [member(1, width=4000), member(2)])
    exact = Group(DuplicateKind.EXACT, [member(1, is_keeper=True), member(2)])
    rank = ranking({1: MARKED, 2: CLEAN}).rank

    assert suggested_keeper(near).file_id == 1  # no ranking: the largest picture
    assert suggested_keeper(near, rank).file_id == 2
    assert suggested_keeper(exact, rank).file_id == 1  # exact copies keep the oldest


# --- answers ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (
            '{"watermark": true, "obscured": false, "quality": 6, "reason": "logo bottom right"}',
            Assessment(watermark=True, obscured=False, quality=6, reason="logo bottom right"),
        ),
        (
            (
                '<think>{"quality": 2}</think>```json\n'
                '{"watermark": "no", "obscured": "yes", "quality": 7.6}\n```'
            ),
            Assessment(watermark=False, obscured=True, quality=8),
        ),
    ],
)
def test_parse_assessment(answer: str, expected: Assessment) -> None:
    assert parse_assessment(answer) == expected


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "Looks fine.",
        '{"watermark": false, "obscured": false}',
        '{"watermark": false, "obscured": false, "quality": 11}',
        '{"watermark": "maybe", "obscured": false, "quality": 5}',
        '{"obscured": false, "quality": 5}',
    ],
)
def test_unusable_assessments_are_errors(answer: str) -> None:
    with pytest.raises(ModelAnswerError):
        parse_assessment(answer)


# --- the command --------------------------------------------------------------------------

BIG, MEDIUM, SMALL = (640, 480), (480, 360), (320, 240)

type Decide = Callable[[tuple[int, int]], Assessment | Exception]


class FakeAssessor(ImageModel[Assessment]):
    """Decides by picture size, which identifies the test photos."""

    name: ClassVar[str] = "fake"
    version: ClassVar[str] = "1"

    def __init__(self, decide: Decide) -> None:
        self.decide = decide
        self.asked: list[tuple[int, int]] = []
        self.loaded_with: dict[str, Any] | None = None

    def load(self, config: Any) -> None:
        self.loaded_with = dict(config)

    def process(self, image: Image.Image) -> Assessment:
        self.asked.append(image.size)
        result = self.decide(image.size)
        if isinstance(result, Exception):
            raise result
        return result

    def unload(self) -> None:
        self.loaded_with = None


class UseAssessor(Protocol):
    def __call__(self, decide: Decide = ..., /) -> FakeAssessor: ...


def big_is_watermarked(size: tuple[int, int]) -> Assessment:
    return MARKED if size == BIG else CLEAN


@pytest.fixture
def use_assessor(monkeypatch: pytest.MonkeyPatch) -> UseAssessor:
    def install(decide: Decide = big_is_watermarked, /) -> FakeAssessor:
        assessor = FakeAssessor(decide)
        monkeypatch.setattr(imvera.cli.duplicates, "OpenAIImageAssessor", lambda: assessor)
        return assessor

    return install


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    return tmp_path / "config.yaml"


@pytest.fixture
def configure(config_file: Path) -> Callable[..., None]:
    """Catalog in tmp_path, EXIF off, a fake model, one request at a time."""

    def write(keeper: dict[str, Any] | None = None, **dedup: Any) -> None:
        config: dict[str, Any] = {
            "catalog": {"database": "catalog.db", "workers": 2},
            "metadata": {"read_exif": False},
            "deduplication": {
                "ai": {"model": "fake-vision", "concurrency": 1},
                "keeper": keeper or {},
                **dedup,
            },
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
def grouped(
    invoke: Callable[..., Result], photos: Path, render_photo: Callable[..., Image.Image]
) -> Path:
    """One picture at three sizes, scanned and grouped as near-duplicates."""
    picture = render_photo(1)
    picture.save(photos / "big.jpg", quality=95)
    picture.resize(MEDIUM).save(photos / "medium.jpg", quality=90)
    picture.resize(SMALL).save(photos / "small.jpg", quality=85)
    invoke("scan", photos)
    invoke("duplicates", "find")
    return photos


def as_json(result: Result) -> Any:
    return json.loads(result.stdout)


def near_group(invoke: Callable[..., Result]) -> dict[str, Any]:
    groups: list[dict[str, Any]] = as_json(
        invoke("duplicates", "list", "--kind", "near", "--format", "json")
    )
    (group,) = groups
    return group


def keeper_name(group: dict[str, Any]) -> str:
    return next(Path(m["path"]).name for m in group["members"] if m["is_keeper"])


@pytest.mark.usefixtures("grouped")
def test_rank_keeps_the_best_copy(invoke: Callable[..., Result], use_assessor: UseAssessor) -> None:
    assert keeper_name(near_group(invoke)) == "big.jpg"  # not ranked yet: the largest picture
    assessor = use_assessor()

    report = as_json(invoke("duplicates", "rank", "--format", "json"))

    assert sorted(assessor.asked) == sorted([BIG, MEDIUM, SMALL])
    assert assessor.loaded_with is None  # unloaded again
    assert report["pictures"] == 3
    assert len(report["assessed"]) == 3
    group = near_group(invoke)
    # big.jpg has a watermark; of the clean copies, medium.jpg has more pixels.
    assert keeper_name(group) == "medium.jpg"
    assert group["keeper_chosen_by"] == ["no_watermark", "resolution"]
    big = next(m for m in group["members"] if m["path"].endswith("big.jpg"))
    assert big["assessment"]["watermark"] is True

    listing = invoke("duplicates", "list").stdout
    assert "keeper chosen by: no_watermark, resolution" in listing
    assert "quality 9, watermark" in listing


@pytest.mark.usefixtures("grouped")
def test_removal_keeps_the_ranked_keeper(
    invoke: Callable[..., Result], use_assessor: UseAssessor, configure: Callable[..., None]
) -> None:
    use_assessor()
    invoke("duplicates", "rank")
    configure(auto_remove=["exact", "near"])

    plan = as_json(invoke("duplicates", "remove", "--dry-run", "--format", "json"))

    assert sorted(Path(r["path"]).name for r in plan["removed"]) == ["big.jpg", "small.jpg"]
    assert {Path(r["keeper"]).name for r in plan["removed"]} == {"medium.jpg"}


@pytest.mark.usefixtures("grouped")
def test_approval_uses_the_ranked_keeper(
    invoke: Callable[..., Result], use_assessor: UseAssessor
) -> None:
    use_assessor()
    invoke("duplicates", "rank")
    group_id = near_group(invoke)["id"]

    (approval,) = as_json(invoke("duplicates", "approve", str(group_id), "--format", "json"))[
        "approved"
    ]

    assert Path(approval["keeper"]).name == "medium.jpg"


@pytest.mark.usefixtures("grouped")
def test_assessments_are_reused(invoke: Callable[..., Result], use_assessor: UseAssessor) -> None:
    use_assessor()
    invoke("duplicates", "rank")
    again = use_assessor()

    report = as_json(invoke("duplicates", "rank", "--format", "json"))

    assert again.asked == []
    assert report["already_assessed"] == 3


@pytest.mark.usefixtures("grouped")
def test_rank_dry_run_and_limit(invoke: Callable[..., Result], use_assessor: UseAssessor) -> None:
    assessor = use_assessor()

    report = as_json(invoke("duplicates", "rank", "--dry-run", "--format", "json"))
    assert report["pending"] == 3
    assert assessor.asked == []
    assert assessor.loaded_with is None

    report = as_json(invoke("duplicates", "rank", "--limit", "1", "--format", "json"))
    assert len(assessor.asked) == 1
    assert report["pending"] == 2
    # Not everything is assessed yet: the AI criteria wait, the largest picture stays.
    assert keeper_name(near_group(invoke)) == "big.jpg"


@pytest.mark.usefixtures("grouped")
def test_configured_order_without_ai_criteria(
    invoke: Callable[..., Result], use_assessor: UseAssessor, configure: Callable[..., None]
) -> None:
    configure(keeper={"order": ["file_size"]})
    assessor = use_assessor()

    result = invoke("duplicates", "rank")

    assert "nothing to assess" in result.stdout
    assert assessor.asked == []
    group = near_group(invoke)
    heaviest = max(group["members"], key=lambda m: m["size_bytes"])
    assert keeper_name(group) == Path(heaviest["path"]).name


@pytest.mark.usefixtures("grouped")
def test_unusable_server_stops_the_run(
    invoke: Callable[..., Result], use_assessor: UseAssessor
) -> None:
    answers: list[Assessment | Exception] = [CLEAN, ModelUnavailableError("Cannot reach it")]
    assessor = use_assessor(lambda _: answers.pop(0))

    report = as_json(invoke("duplicates", "rank", "--format", "json", expect=1))

    assert "Cannot reach" in report["stopped"]
    assert len(assessor.asked) == 2
    assert len(report["assessed"]) == 1
    again = use_assessor()
    invoke("duplicates", "rank")
    assert len(again.asked) == 2  # the first assessment was stored


@pytest.mark.usefixtures("grouped")
def test_failed_pictures_are_reported_and_asked_again(
    invoke: Callable[..., Result], use_assessor: UseAssessor
) -> None:
    use_assessor(lambda _: ModelAnswerError("no JSON quality in the answer"))

    result = invoke("duplicates", "rank")

    # Three failures: fewer than five in a row, so the run finishes.
    assert "Assessed 0 pictures, 3 failed" in result.stdout
    assert "no JSON quality in the answer" in result.stdout
    again = use_assessor()
    invoke("duplicates", "rank")
    assert len(again.asked) == 3


@pytest.mark.usefixtures("grouped")
def test_rank_needs_a_model(invoke: Callable[..., Result], configure: Callable[..., None]) -> None:
    configure(ai={"model": ""})

    result = invoke("duplicates", "rank", expect=1)

    assert "deduplication.ai.model" in result.output
