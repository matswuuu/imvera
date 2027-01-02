"""Apply, remove and read tags.

Manual tags (source `manual`) change only through `add_manual_tags` / `remove_manual_tags`,
i.e. on explicit user request. `replace_model_tags`, the entry point for automated
taggers, refuses the manual source and only touches rows of the model it names.
"""

from collections import defaultdict
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from imvera.config import TaggingMethod
from imvera.storage import utcnow
from imvera.tagging.schema import COSPLAY_SOURCE, MANUAL_SOURCE, WEB_SOURCE, ImageTag, Tag
from imvera.tagging.tags import TagName

_METHODS: dict[str, TaggingMethod] = {COSPLAY_SOURCE: "cosplay", WEB_SOURCE: "web"}


@dataclass(frozen=True, slots=True)
class AppliedTag:
    tag: TagName
    source: str
    source_version: str | None
    confidence: float

    @property
    def is_manual(self) -> bool:
        return self.source == MANUAL_SOURCE


@dataclass(frozen=True, slots=True)
class TagChange:
    image_id: int
    tag: TagName


def add_manual_tags(
    session: Session,
    image_ids: Sequence[int],
    tags: Sequence[TagName],
    *,
    dry_run: bool = False,
) -> list[TagChange]:
    """Tag every image with every tag. Returns the (image, tag) pairs that were missing,
    and adds them unless `dry_run`."""
    image_ids = list(dict.fromkeys(image_ids))
    tags = list(dict.fromkeys(tags))
    existing = {(row.image_id, tag) for row, tag in _manual_rows(session, image_ids)}
    changes = [
        TagChange(image_id, tag)
        for image_id in image_ids
        for tag in tags
        if (image_id, tag) not in existing
    ]
    if dry_run or not changes:
        return changes

    tag_rows = get_or_create_tags(session, {change.tag for change in changes})
    now = utcnow()
    session.add_all(
        ImageTag(
            image_id=change.image_id,
            tag_id=tag_rows[change.tag].id,
            source=MANUAL_SOURCE,
            source_version=None,
            confidence=1.0,
            created_at=now,
        )
        for change in changes
    )
    return changes


def remove_manual_tags(
    session: Session,
    image_ids: Sequence[int],
    tags: Sequence[TagName],
    *,
    dry_run: bool = False,
) -> list[TagChange]:
    """Remove manual tags from images. Tags from models are left alone."""
    wanted = set(tags)
    matching = [(row, tag) for row, tag in _manual_rows(session, image_ids) if tag in wanted]
    if not dry_run:
        for row, _ in matching:
            session.delete(row)
    return [TagChange(row.image_id, tag) for row, tag in matching]


def carry_over_manual_tags(session: Session, moves: Iterable[tuple[int, int]]) -> int:
    """Copy manual tags from old to new content, for files whose content changed (edited,
    re-saved, metadata written by another tool). Returns the number of tags added.

    The old content keeps its tags: other copies of it may still exist.
    """
    moves = [(old, new) for old, new in moves if old != new]
    if not moves:
        return 0
    tags_by_image: dict[int, list[TagName]] = defaultdict(list)
    for row, tag in _manual_rows(session, {old for old, _ in moves}):
        tags_by_image[row.image_id].append(tag)
    added = 0
    for old, new in moves:
        if tags_by_image.get(old):
            added += len(add_manual_tags(session, [new], tags_by_image[old]))
    return added


def replace_model_tags(
    session: Session,
    image_id: int,
    *,
    source: str,
    source_version: str,
    predictions: Iterable[tuple[TagName, float]],
) -> None:
    """Replace one model's tags on an image with fresh predictions (tag, confidence).

    Only rows whose source is `source` change; manual tags and other models' tags stay.
    """
    if source == MANUAL_SOURCE:
        msg = "automated tagging must not write or replace manual tags"
        raise ValueError(msg)
    best: dict[TagName, float] = {}
    for tag, confidence in predictions:
        if not 0.0 <= confidence <= 1.0:
            msg = f"confidence for {tag} must be within [0, 1], got {confidence}"
            raise ValueError(msg)
        best[tag] = max(confidence, best.get(tag, 0.0))

    session.execute(
        delete(ImageTag).where(ImageTag.image_id == image_id, ImageTag.source == source)
    )
    if not best:
        return
    tag_rows = get_or_create_tags(session, best.keys())
    now = utcnow()
    session.add_all(
        ImageTag(
            image_id=image_id,
            tag_id=tag_rows[tag].id,
            source=source,
            source_version=source_version,
            confidence=confidence,
            created_at=now,
        )
        for tag, confidence in best.items()
    )


def tags_for_images(session: Session, image_ids: Iterable[int]) -> dict[int, list[AppliedTag]]:
    stmt = (
        select(ImageTag)
        .join(ImageTag.tag)
        .where(ImageTag.image_id.in_(set(image_ids)))
        .order_by(Tag.namespace, Tag.name, ImageTag.source)
    )
    result: dict[int, list[AppliedTag]] = defaultdict(list)
    for row in session.scalars(stmt):
        result[row.image_id].append(
            AppliedTag(
                tag=TagName(row.tag.namespace, row.tag.name),
                source=row.source,
                source_version=row.source_version,
                confidence=row.confidence,
            )
        )
    return dict(result)


def outranked_tags(
    applied: Iterable[AppliedTag], order: Sequence[TaggingMethod]
) -> set[AppliedTag]:
    """The tags of one image that a more trusted method overrules: in each namespace, only
    the first method in `order` with any tag counts. Manual tags, and tags from methods not
    in `order`, neither overrule nor are overruled."""
    ranked = [
        (order.index(method), tag)
        for tag in applied
        if not tag.is_manual and (method := _method(tag.source)) in order
    ]
    best: dict[str, int] = {}
    for rank, tag in ranked:
        namespace = tag.tag.namespace
        best[namespace] = min(rank, best.get(namespace, rank))
    return {tag for rank, tag in ranked if rank > best[tag.tag.namespace]}


def filled_namespaces(session: Session, methods: Collection[TaggingMethod]) -> dict[int, set[str]]:
    """Image -> the namespaces in which one of `methods` has tagged it."""
    stmt = (
        select(ImageTag.image_id, ImageTag.source, Tag.namespace)
        .join(ImageTag.tag)
        .where(ImageTag.source != MANUAL_SOURCE)
        .distinct()
    )
    filled: dict[int, set[str]] = defaultdict(set)
    for image_id, source, namespace in session.execute(stmt):
        if _method(source) in methods:
            filled[image_id].add(namespace)
    return dict(filled)


def _method(source: str) -> TaggingMethod:
    """The method behind an automated tag's source."""
    return _METHODS.get(source, "ai")


def get_or_create_tags(session: Session, names: Iterable[TagName]) -> dict[TagName, Tag]:
    wanted = set(names)
    found: dict[TagName, Tag] = {}
    if wanted:
        stmt = select(Tag).where(Tag.name.in_({name.name for name in wanted}))
        for row in session.scalars(stmt):
            key = TagName(row.namespace, row.name)
            if key in wanted:
                found[key] = row
    missing = wanted - found.keys()
    if missing:
        now = utcnow()
        for name in sorted(missing):
            found[name] = Tag(namespace=name.namespace, name=name.name, created_at=now)
            session.add(found[name])
        session.flush()
    return found


def _manual_rows(session: Session, image_ids: Iterable[int]) -> list[tuple[ImageTag, TagName]]:
    stmt = (
        select(ImageTag)
        .join(ImageTag.tag)
        .where(ImageTag.image_id.in_(set(image_ids)), ImageTag.source == MANUAL_SOURCE)
    )
    return [(row, TagName(row.tag.namespace, row.tag.name)) for row in session.scalars(stmt)]
