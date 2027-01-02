"""`imvera watch` and the `imvera.workers` loop and file watcher behind it."""

import json
import logging
import threading
import time
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any, ClassVar

import pytest
import yaml
from PIL import Image
from typer.testing import CliRunner, Result

import imvera.cli.duplicates
import imvera.cli.tags
from imvera.cli import app
from imvera.cli.common import AppState
from imvera.cli.watch import _Pipeline
from imvera.config import ConfigError, load_settings
from imvera.quality import Assessment
from imvera.tagging import TagName
from imvera.tagging.models import ImageModel, TagPrediction
from imvera.tagging.models.openai_vision import ModelUnavailableError
from imvera.tagging.web_search import WebClues
from imvera.workers import ChangeWatcher, Trigger, WatchLoop, is_relevant

# --- which events count ---------------------------------------------------------------------

EXTENSIONS = frozenset({".jpg", ".png"})
TRASH = "/data/trash"


@pytest.mark.parametrize(
    ("event_type", "is_directory", "paths", "expected"),
    [
        ("created", False, ["/p/a.jpg", ""], True),
        ("closed", False, ["/p/A.JPG", ""], True),
        ("deleted", False, ["/p/a.png", ""], True),
        ("modified", False, ["/p/a.jpg", ""], True),
        ("moved", False, ["/p/a.tmp", "/p/a.jpg"], True),  # a download renamed into place
        ("moved", False, ["/p/a.jpg", "/elsewhere/a.txt"], True),
        ("opened", False, ["/p/a.jpg", ""], False),  # imvera's own scans read files
        ("closed_no_write", False, ["/p/a.jpg", ""], False),
        ("attrib", False, ["/p/a.jpg", ""], False),
        ("created", False, ["/p/a.jpg.xmp", ""], False),  # sidecars are not images
        ("created", False, ["/p/notes.txt", ""], False),
        ("created", True, ["/p/new-folder", ""], True),
        ("moved", True, ["/p/old", "/p/new"], True),
        ("deleted", True, ["/p/old", ""], True),
        ("modified", True, ["/p/folder", ""], False),  # its files report their own events
        ("created", False, [f"{TRASH}/1/a.jpg", ""], False),
        ("moved", False, ["/p/a.jpg", f"{TRASH}/1/a.jpg"], True),  # the original is gone
        ("created", False, ["/data/trash-other/a.jpg", ""], True),
        ("events_lost", False, ["", ""], True),
    ],
)
def test_relevant_events(
    event_type: str, is_directory: bool, paths: list[str], expected: bool
) -> None:
    relevant = is_relevant(event_type, is_directory, paths, extensions=EXTENSIONS, ignored=[TRASH])
    assert relevant is expected


# --- when runs happen -----------------------------------------------------------------------


class Recorder:
    def __init__(self) -> None:
        self.triggers: list[Trigger] = []
        self.ran = threading.Event()

    def __call__(self, trigger: Trigger) -> None:
        self.triggers.append(trigger)
        self.ran.set()

    def wait(self, count: int, timeout: float = 5) -> None:
        deadline = time.monotonic() + timeout
        while len(self.triggers) < count and time.monotonic() < deadline:
            self.ran.wait(0.01)
            self.ran.clear()
        assert len(self.triggers) >= count, self.triggers


def start_loop(loop: WatchLoop) -> threading.Thread:
    thread = threading.Thread(target=loop.run, daemon=True)
    thread.start()
    return thread


def test_once_runs_a_single_time() -> None:
    record = Recorder()
    WatchLoop(record, interval=timedelta(0), debounce=timedelta(0)).run(once=True)
    assert record.triggers == [Trigger.START]


def test_changes_run_once_they_settle() -> None:
    record = Recorder()
    loop = WatchLoop(record, interval=timedelta(0), debounce=timedelta(milliseconds=200))
    thread = start_loop(loop)
    record.wait(1)

    started = time.monotonic()
    for _ in range(5):  # a burst of changes makes one run
        loop.notify_change()
        time.sleep(0.02)
    record.wait(2)
    loop.stop()
    thread.join(5)

    assert time.monotonic() - started >= 0.2
    assert record.triggers == [Trigger.START, Trigger.CHANGE]
    assert not thread.is_alive()


def test_interval_runs_without_changes() -> None:
    record = Recorder()
    loop = WatchLoop(record, interval=timedelta(milliseconds=50), debounce=timedelta(0))
    thread = start_loop(loop)
    record.wait(3)
    loop.stop()
    thread.join(5)

    assert record.triggers[:3] == [Trigger.START, Trigger.INTERVAL, Trigger.INTERVAL]


def test_changes_during_a_run_lead_to_another_run() -> None:
    triggers: list[Trigger] = []
    loop: WatchLoop

    def run(trigger: Trigger) -> None:
        triggers.append(trigger)
        if trigger is Trigger.START:
            loop.notify_change()  # e.g. the run moved a file to the trash
        else:
            loop.stop()

    loop = WatchLoop(run, interval=timedelta(0), debounce=timedelta(0))
    thread = start_loop(loop)
    thread.join(5)

    assert triggers == [Trigger.START, Trigger.CHANGE]


def test_stop_wakes_an_idle_loop() -> None:
    record = Recorder()
    loop = WatchLoop(record, interval=timedelta(0), debounce=timedelta(0))
    thread = start_loop(loop)
    record.wait(1)
    loop.stop()
    thread.join(5)
    assert not thread.is_alive()


# --- the file watcher ------------------------------------------------------------------------


def test_watcher_reports_new_images_but_not_the_trash(tmp_path: Path) -> None:
    root = tmp_path / "photos"
    trash = root / "trash"
    trash.mkdir(parents=True)
    changed = threading.Event()
    watcher = ChangeWatcher(
        [root], changed.set, extensions=EXTENSIONS, ignored=[trash], follow_symlinks=False
    )
    assert watcher.start()
    try:
        (trash / "old.jpg").write_bytes(b"x")
        (root / "notes.txt").write_text("not an image")
        assert not changed.wait(0.5)

        (root / "new.jpg").write_bytes(b"x")
        assert changed.wait(5)
    finally:
        watcher.stop()


# --- the command ---------------------------------------------------------------------------

BIG, MEDIUM = (640, 480), (480, 360)
RAIDEN = TagName("character", "Raiden Shogun")
CLEAN = Assessment(watermark=False, obscured=False, quality=7)
MARKED = Assessment(watermark=True, obscured=False, quality=9)


class FakeImageModel[T](ImageModel[T]):
    """Answers by picture size, which identifies the test photos."""

    name: ClassVar[str] = "fake"
    version: ClassVar[str] = "1"

    def __init__(self, decide: Callable[[tuple[int, int]], T | Exception]) -> None:
        self.decide = decide
        self.asked: list[tuple[int, int]] = []

    def load(self, config: Any) -> None:
        pass

    def process(self, image: Image.Image) -> T:
        self.asked.append(image.size)
        result = self.decide(image.size)
        if isinstance(result, Exception):
            raise result
        return result

    def unload(self) -> None:
        pass


def big_is_marked(size: tuple[int, int]) -> Assessment:
    return MARKED if size == BIG else CLEAN


def unreachable(_: tuple[int, int]) -> Exception:
    return ModelUnavailableError("Cannot reach it")


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    return tmp_path / "config.yaml"


@pytest.fixture
def configure(config_file: Path) -> Callable[..., None]:
    def write(**overrides: Any) -> None:
        config: dict[str, Any] = {
            "catalog": {"database": "catalog.db", "workers": 2},
            "metadata": {"read_exif": False},
            **overrides,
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
def library(photos: Path, render_photo: Callable[..., Image.Image]) -> Path:
    """An exact copy (a.jpg) and a near-duplicate pair (big.jpg, medium.jpg)."""
    render_photo(2, BIG).save(photos / "a.jpg", quality=95)
    (photos / "a-copy.jpg").write_bytes((photos / "a.jpg").read_bytes())
    picture = render_photo(1, BIG)
    picture.save(photos / "big.jpg", quality=95)
    picture.resize(MEDIUM).save(photos / "medium.jpg", quality=90)
    return photos


def as_json(result: Result) -> Any:
    return json.loads(result.stdout)


def trashed_paths(invoke: Callable[..., Result]) -> set[str]:
    return {
        Path(item["original_path"]).name for item in as_json(invoke("trash", "list", "-f", "json"))
    }


def test_watch_once_scans_and_removes_exact_duplicates(
    invoke: Callable[..., Result], library: Path
) -> None:
    invoke("watch", library, "--once")

    assert trashed_paths(invoke) == {"a-copy.jpg"}  # auto_remove: [exact] by default
    assert not (library / "a-copy.jpg").exists()
    groups = as_json(invoke("duplicates", "list", "-f", "json"))
    assert {group["kind"] for group in groups} == {"near"}


def test_watch_dry_run_changes_nothing(
    invoke: Callable[..., Result], library: Path, tmp_path: Path
) -> None:
    invoke("watch", library, "--once", "--dry-run")

    assert (library / "a-copy.jpg").exists()
    assert not (tmp_path / "catalog.db").exists()


def test_watch_steps_can_be_switched_off(
    invoke: Callable[..., Result], configure: Callable[..., None], library: Path
) -> None:
    configure(watch={"deduplication": {"remove": False}})
    invoke("watch", library, "--once")

    assert (library / "a-copy.jpg").exists()
    assert len(as_json(invoke("duplicates", "list", "-f", "json"))) == 2


def test_watch_tags_with_the_vision_model(
    invoke: Callable[..., Result],
    configure: Callable[..., None],
    library: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tagger = FakeImageModel[list[TagPrediction]](lambda _: [TagPrediction(RAIDEN, 0.9)])
    monkeypatch.setattr(imvera.cli.tags, "OpenAIImageTagger", lambda: tagger)
    configure(
        deduplication={"ai": {"model": "fake-vision", "concurrency": 1}},
        watch={"deduplication": {"ai_check": False, "rank": False}},
    )
    invoke("watch", library, "--once")

    assert len(tagger.asked) == 3  # a.jpg and its copy are one picture
    (entry,) = as_json(invoke("tag", "list", library / "big.jpg", "-f", "json"))
    assert [t["tag"] for t in entry["tags"]] == [str(RAIDEN)]


@pytest.mark.parametrize("enabled", [False, True])
def test_watch_searches_the_web_only_when_listed_in_the_order(
    invoke: Callable[..., Result],
    configure: Callable[..., None],
    library: Path,
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
) -> None:
    searcher = FakeImageModel[WebClues](lambda _: WebClues())
    monkeypatch.setattr(imvera.cli.tags, "GoogleWebSearch", lambda: searcher)
    tagger = FakeImageModel[list[TagPrediction]](lambda _: [TagPrediction(RAIDEN, 0.9)])
    monkeypatch.setattr(imvera.cli.tags, "OpenAIImageTagger", lambda: tagger)
    configure(
        deduplication={"ai": {"model": "fake-vision", "concurrency": 1}},
        watch={
            "deduplication": {"ai_check": False, "rank": False},
        },
        **({"tagging": {"order": ["web", "ai"]}} if enabled else {}),
    )
    invoke("watch", library, "--once", "--dry-run")
    assert searcher.asked == []

    invoke("watch", library, "--once")
    assert len(searcher.asked) == (3 if enabled else 0)
    assert len(tagger.asked) == 3


def test_near_duplicates_wait_for_their_assessment(
    invoke: Callable[..., Result],
    configure: Callable[..., None],
    library: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configure(
        deduplication={
            "ai": {"model": "fake-vision", "concurrency": 1},
            "auto_remove": ["exact", "near"],
        },
        watch={"tagging": False, "deduplication": {"ai_check": False}},
    )
    down = FakeImageModel[Assessment](unreachable)
    monkeypatch.setattr(imvera.cli.duplicates, "OpenAIImageAssessor", lambda: down)

    # The server is down: without an assessment big.jpg (more pixels, but watermarked) would
    # be kept, so only the exact copy goes.
    invoke("watch", library, "--once", expect=1)
    assert trashed_paths(invoke) == {"a-copy.jpg"}

    up = FakeImageModel[Assessment](big_is_marked)
    monkeypatch.setattr(imvera.cli.duplicates, "OpenAIImageAssessor", lambda: up)
    invoke("watch", library, "--once")
    assert trashed_paths(invoke) == {"a-copy.jpg", "big.jpg"}
    assert (library / "medium.jpg").exists()


def test_a_failed_scan_skips_everything_else(
    invoke: Callable[..., Result], library: Path, tmp_path: Path
) -> None:
    invoke("scan", library)
    empty = tmp_path / "unmounted"
    empty.mkdir()
    for path in library.iterdir():  # looks like an unmounted drive
        path.rename(empty / path.name)

    result = invoke("watch", library, "--once", expect=1)

    assert "scan failed" in result.output
    assert trashed_paths(invoke) == set()


def test_a_change_run_stops_when_the_scan_found_nothing(
    library: Path, config_file: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config_file.write_text(
        yaml.safe_dump({"catalog": {"database": "catalog.db"}, "metadata": {"read_exif": False}})
    )
    state = AppState(settings=load_settings(config_file), config_file=config_file)
    pipeline = _Pipeline(state, [library], dry_run=False, stopping=lambda: False)
    pipeline.run(Trigger.START)
    caplog.clear()

    with caplog.at_level(logging.INFO, logger="imvera.cli.watch"):
        pipeline.run(Trigger.CHANGE)

    messages = [record.getMessage() for record in caplog.records]
    assert "Nothing changed; skipping the other steps" in messages
    assert not any(message.startswith("duplicates") for message in messages)


def test_watch_needs_a_way_to_run_again(config_file: Path) -> None:
    config_file.write_text(yaml.safe_dump({"watch": {"on_change": False, "interval": 0}}))
    with pytest.raises(ConfigError, match="on_change"):
        load_settings(config_file)
