"""The `ai` method of `imvera tag`: ask a vision model to tag pictures, and store its tags.

Tags attach to image content and are stored as `image_tags` rows whose source is the
model name as the server knows it (source_version: the tagger version), next to manual
tags, which are never touched. `image_taggings` records each picture a model has tagged,
also when it found nothing worth keeping, so each picture is asked about once per model
and tagger version (unless `retag`). Which pictures to tag is the caller's choice.

The SQLite write lock is only held for the short write after each wave of requests, never
while pictures are decoded or the model is thinking; an interrupted run keeps the tags of
the waves it finished.
"""

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from imvera.config import AiDuplicateSettings
from imvera.storage import Database, utcnow
from imvera.tagging.models.base import ImageModel, TagPrediction
from imvera.tagging.models.batch import Answered, ask_in_waves
from imvera.tagging.schema import MANUAL_SOURCE, ImageTagging
from imvera.tagging.service import replace_model_tags


@dataclass(frozen=True, slots=True)
class TagTarget:
    image_id: int
    path: str
    """A present file of the image; the one whose picture is sent."""


@dataclass(frozen=True, slots=True)
class TaggedImage:
    target: TagTarget
    tags: list[TagPrediction]
    """The tags stored: at or above `min_confidence`, at most `max_tags`, best first."""
    dropped: int = 0
    """Tags the model gave that were not stored (below `min_confidence` or over `max_tags`)."""


@dataclass(frozen=True, slots=True)
class FailedImage:
    target: TagTarget
    message: str
    unreadable: bool = False
    """The picture could not be read; the model was not asked."""


@dataclass(slots=True)
class TaggingReport:
    dry_run: bool
    model: str
    tagger_version: str
    min_confidence: float
    targets: int = 0
    already_tagged: int = 0
    """Pictures this model tagged in an earlier run (not asked again unless `retag`)."""
    pending: int = 0
    """Pictures left for a later run (over the limit); in a dry run, those it would ask about."""
    tagged: list[TaggedImage] = field(default_factory=list[TaggedImage])
    failed: list[FailedImage] = field(default_factory=list[FailedImage])
    stopped: str | None = None
    """Why the run stopped before asking about every picture it meant to; None if it didn't."""


def run_tagging(
    database: Database,
    connection: AiDuplicateSettings,
    targets: Sequence[TagTarget],
    *,
    tagger_version: str,
    tagger: ImageModel[list[TagPrediction]] | None,
    min_confidence: float,
    max_tags: int,
    limit: int = 0,
    retag: bool = False,
    dry_run: bool = False,
) -> TaggingReport:
    """Ask `tagger` about the `targets` the model (`connection.model`) has not tagged yet
    (every target with `retag`), at most `limit` of them (0: no cap), and store the tags.
    `tagger` must be loaded; it may be None in a dry run, which asks nothing and writes
    nothing."""
    if connection.model == MANUAL_SOURCE:
        msg = f"a model named {MANUAL_SOURCE!r} would be confused with manual tags"
        raise ValueError(msg)
    report = TaggingReport(
        dry_run=dry_run,
        model=connection.model,
        tagger_version=tagger_version,
        min_confidence=min_confidence,
    )
    first: dict[int, TagTarget] = {}
    for target in targets:
        first.setdefault(target.image_id, target)
    unique = list(first.values())
    report.targets = len(unique)
    with database.session() as session:
        with session.begin():
            known = tagged_image_ids(
                session, connection.model, tagger_version, [t.image_id for t in unique]
            )
        report.already_tagged = len(known)
        todo = unique if retag else [target for target in unique if target.image_id not in known]
        if limit:
            report.pending = max(0, len(todo) - limit)
            todo = todo[:limit]
        if dry_run or tagger is None:
            report.pending += len(todo)
            return report

        def save(answered: list[Answered[TagTarget, list[TagPrediction]]]) -> None:
            kept = [
                keep_tags(item.item, item.result, min_confidence, max_tags) for item in answered
            ]
            with session.begin():
                save_tags(session, connection.model, tagger_version, kept)
            report.tagged.extend(kept)

        run = ask_in_waves(
            tagger,
            todo,
            path_of=lambda target: target.path,
            save=save,
            concurrency=connection.concurrency,
            max_image_size=connection.max_image_size,
            action="tag",
        )
        report.failed.extend(
            FailedImage(item.item, item.message, unreadable=item.unreadable) for item in run.failed
        )
        report.stopped = run.stopped
        report.pending += len(todo) - run.sent
    return report


def keep_tags(
    target: TagTarget, predictions: Iterable[TagPrediction], min_confidence: float, max_tags: int
) -> TaggedImage:
    """The predictions worth storing: at or above `min_confidence`, the `max_tags` most
    confident ones. Pure computation."""
    predictions = list(predictions)
    confident = sorted(
        (p for p in predictions if p.confidence >= min_confidence),
        key=lambda p: (-p.confidence, p.tag),
    )
    kept = confident[:max_tags]
    return TaggedImage(target, kept, dropped=len(predictions) - len(kept))


def save_tags(
    session: Session, model: str, tagger_version: str, tagged: Iterable[TaggedImage]
) -> None:
    """Replace the model's tags on each image and record that it was tagged. Manual tags
    and other models' tags stay as they are."""
    now = utcnow()
    for item in tagged:
        replace_model_tags(
            session,
            item.target.image_id,
            source=model,
            source_version=tagger_version,
            predictions=((p.tag, p.confidence) for p in item.tags),
        )
        session.merge(
            ImageTagging(
                image_id=item.target.image_id,
                model=model,
                tagger_version=tagger_version,
                tag_count=len(item.tags),
                tagged_at=now,
            )
        )


def tagged_image_ids(
    session: Session, model: str, tagger_version: str, image_ids: Collection[int]
) -> set[int]:
    """The images of `image_ids` that `model` tagged with this tagger version."""
    wanted = set(image_ids)
    if not wanted:
        return set()
    stmt = select(ImageTagging.image_id).where(
        ImageTagging.model == model, ImageTagging.tagger_version == tagger_version
    )
    # Filtered here, not with IN (...): the list may exceed SQLite's variable limit.
    return {image_id for image_id in session.scalars(stmt) if image_id in wanted}
