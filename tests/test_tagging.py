from collections.abc import Mapping
from typing import Any

import pytest
from PIL import Image as PILImage
from sqlalchemy.orm import Session

from imvera.catalog import Image
from imvera.storage import Database, utcnow
from imvera.tagging import (
    MANUAL_SOURCE,
    InvalidTagError,
    TagName,
    add_manual_tags,
    remove_manual_tags,
    replace_model_tags,
    tags_for_images,
)
from imvera.tagging.models import (
    ImageModel,
    ModelNotFoundError,
    TagPrediction,
    available_models,
    load_model_class,
    loaded,
)

RAIDEN = TagName.parse("character:Raiden Shogun")
CON = TagName.parse("event:Comic Con 2026")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("character:Raiden Shogun", ("character", "Raiden Shogun")),
        ("  Character :  Raiden   Shogun ", ("character", "Raiden Shogun")),
        ("series:Re:Zero", ("series", "Re:Zero")),
        ("photographer:@some.one", ("photographer", "@some.one")),
    ],
)
def test_parse_tag(text: str, expected: tuple[str, str]) -> None:
    tag = TagName.parse(text)

    assert (tag.namespace, tag.name) == expected
    assert str(tag) == f"{expected[0]}:{expected[1]}"


@pytest.mark.parametrize(
    "text", ["no-namespace", ":empty namespace", "character:", "bad ns:x", "-dash:x"]
)
def test_invalid_tags(text: str) -> None:
    with pytest.raises(InvalidTagError):
        TagName.parse(text)


@pytest.fixture
def image_ids(db: Database) -> list[int]:
    now = utcnow()
    with db.session() as session, session.begin():
        images = [
            Image(sha256=f"{i:064x}", size_bytes=1, analyzed_at=now, created_at=now)
            for i in range(2)
        ]
        session.add_all(images)
        session.flush()
        return [image.id for image in images]


def tag_strings(session: Session, image_id: int) -> list[tuple[str, str]]:
    return [(str(t.tag), t.source) for t in tags_for_images(session, [image_id]).get(image_id, [])]


def test_add_manual_tags_is_idempotent(db: Database, image_ids: list[int]) -> None:
    with db.session() as session, session.begin():
        first = add_manual_tags(session, image_ids, [RAIDEN, CON])
        second = add_manual_tags(session, image_ids, [RAIDEN, CON])

    assert len(first) == 4
    assert second == []
    with db.session() as session:
        assert tag_strings(session, image_ids[0]) == [
            ("character:Raiden Shogun", MANUAL_SOURCE),
            ("event:Comic Con 2026", MANUAL_SOURCE),
        ]


def test_dry_run_reports_without_writing(db: Database, image_ids: list[int]) -> None:
    with db.session() as session, session.begin():
        changes = add_manual_tags(session, image_ids[:1], [RAIDEN], dry_run=True)

    assert [(c.image_id, c.tag) for c in changes] == [(image_ids[0], RAIDEN)]
    with db.session() as session:
        assert tag_strings(session, image_ids[0]) == []


def test_remove_manual_tags(db: Database, image_ids: list[int]) -> None:
    with db.session() as session, session.begin():
        add_manual_tags(session, image_ids, [RAIDEN, CON])
        would_remove = remove_manual_tags(session, image_ids[:1], [RAIDEN], dry_run=True)
        removed = remove_manual_tags(session, image_ids[:1], [RAIDEN])

    assert would_remove == removed
    with db.session() as session:
        assert tag_strings(session, image_ids[0]) == [("event:Comic Con 2026", MANUAL_SOURCE)]
        assert len(tag_strings(session, image_ids[1])) == 2


def test_model_tags_never_touch_manual_tags(db: Database, image_ids: list[int]) -> None:
    image_id = image_ids[0]
    with db.session() as session, session.begin():
        add_manual_tags(session, [image_id], [RAIDEN])
        replace_model_tags(
            session,
            image_id,
            source="test-tagger",
            source_version="1",
            predictions=[(RAIDEN, 0.9), (CON, 0.4)],
        )
        replace_model_tags(
            session, image_id, source="test-tagger", source_version="2", predictions=[]
        )

    with db.session() as session:
        assert tag_strings(session, image_id) == [("character:Raiden Shogun", MANUAL_SOURCE)]


def test_model_and_manual_tags_coexist(db: Database, image_ids: list[int]) -> None:
    image_id = image_ids[0]
    with db.session() as session, session.begin():
        add_manual_tags(session, [image_id], [RAIDEN])
        replace_model_tags(
            session, image_id, source="test-tagger", source_version="1", predictions=[(RAIDEN, 0.8)]
        )
        # Removing manual tags leaves the model's tag alone.
        remove_manual_tags(session, [image_id], [RAIDEN])

    with db.session() as session:
        (applied,) = tags_for_images(session, [image_id])[image_id]
    assert (applied.source, applied.source_version, applied.confidence) == ("test-tagger", "1", 0.8)
    assert not applied.is_manual


def test_automated_tagging_cannot_use_the_manual_source(db: Database, image_ids: list[int]) -> None:
    with db.session() as session, pytest.raises(ValueError, match="manual"):
        replace_model_tags(
            session, image_ids[0], source=MANUAL_SOURCE, source_version="1", predictions=[]
        )


def test_confidence_must_be_a_probability(db: Database, image_ids: list[int]) -> None:
    with db.session() as session, pytest.raises(ValueError, match="confidence"):
        replace_model_tags(
            session, image_ids[0], source="m", source_version="1", predictions=[(RAIDEN, 1.5)]
        )


class FakeTagger(ImageModel[list[TagPrediction]]):
    name = "fake-tagger"
    version = "0.1"

    def __init__(self) -> None:
        self.threshold: float | None = None

    def load(self, config: Mapping[str, Any]) -> None:
        self.threshold = float(config["threshold"])

    def process(self, image: PILImage.Image) -> list[TagPrediction]:
        assert self.threshold is not None, "process() called before load()"
        return [TagPrediction(TagName("color", "red"), 1.0)] if image.getpixel((0, 0)) else []

    def unload(self) -> None:
        self.threshold = None


def test_model_interface_lifecycle() -> None:
    model = FakeTagger()

    with loaded(model, {"threshold": 0.5}) as active:
        assert active.process(PILImage.new("RGB", (4, 4), "red")) == [
            TagPrediction(TagName("color", "red"), 1.0)
        ]
    assert model.threshold is None


def test_unknown_model_is_a_clear_error() -> None:
    assert "definitely-not-installed" not in available_models()
    with pytest.raises(ModelNotFoundError, match="definitely-not-installed"):
        load_model_class("definitely-not-installed")
