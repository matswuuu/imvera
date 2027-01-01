"""`imvera duplicates rank`: ask a vision model about pictures and store what it saw.

Assessments attach to image content and are stored per model and assessor version in
`image_assessments`, so each picture is asked about once. The caller decides which
pictures matter (the CLI picks the members of near and ai duplicate groups); ranking them
is `imvera.quality.ranking`'s job.

The SQLite write lock is only held for the short write after each wave of requests, never
while pictures are decoded or the model is thinking; an interrupted run keeps the
assessments of the waves it finished.
"""

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from imvera.config import AiDuplicateSettings
from imvera.quality.ranking import Assessment
from imvera.quality.schema import ImageAssessment
from imvera.storage import Database, utcnow
from imvera.tagging.models.base import ImageModel
from imvera.tagging.models.batch import Answered, ask_in_waves


@dataclass(frozen=True, slots=True)
class AssessTarget:
    image_id: int
    path: str
    """A present file of the image; the one whose picture is sent."""


@dataclass(frozen=True, slots=True)
class AssessedImage:
    target: AssessTarget
    assessment: Assessment


@dataclass(frozen=True, slots=True)
class FailedImage:
    target: AssessTarget
    message: str
    unreadable: bool = False
    """The picture could not be read; the model was not asked."""


@dataclass(slots=True)
class AssessmentReport:
    dry_run: bool
    model: str
    assessor_version: str
    targets: int = 0
    already_assessed: int = 0
    """Pictures this model assessed in an earlier run."""
    pending: int = 0
    """Pictures left for a later run (over the limit); in a dry run, those it would ask about."""
    assessed: list[AssessedImage] = field(default_factory=list[AssessedImage])
    failed: list[FailedImage] = field(default_factory=list[FailedImage])
    stopped: str | None = None
    """Why the run stopped before asking about every picture it meant to; None if it didn't."""


def run_assessment(
    database: Database,
    settings: AiDuplicateSettings,
    targets: Sequence[AssessTarget],
    *,
    assessor_version: str,
    assessor: ImageModel[Assessment] | None,
    limit: int = 0,
    dry_run: bool = False,
) -> AssessmentReport:
    """Ask `assessor` about the `targets` it has not assessed yet, at most `limit` of them
    (0: no cap), and store the assessments. `assessor` must be loaded; it may be None in a
    dry run, which asks nothing and writes nothing."""
    report = AssessmentReport(
        dry_run=dry_run, model=settings.model, assessor_version=assessor_version
    )
    first: dict[int, AssessTarget] = {}
    for target in targets:
        first.setdefault(target.image_id, target)
    unique = list(first.values())
    report.targets = len(unique)
    with database.session() as session:
        with session.begin():
            known = load_assessments(
                session, settings.model, assessor_version, [t.image_id for t in unique]
            )
        todo = [target for target in unique if target.image_id not in known]
        report.already_assessed = len(unique) - len(todo)
        if limit:
            report.pending = max(0, len(todo) - limit)
            todo = todo[:limit]
        if dry_run or assessor is None:
            report.pending += len(todo)
            return report
        asked = _ask(session, assessor, todo, report, settings)
        report.pending += len(todo) - asked
    return report


def load_assessments(
    session: Session, model: str, assessor_version: str, image_ids: Collection[int] | None = None
) -> dict[int, Assessment]:
    """Stored assessments of `model` with this assessor version, by image id (only those of
    `image_ids` unless it is None)."""
    stmt = select(ImageAssessment).where(
        ImageAssessment.model == model, ImageAssessment.assessor_version == assessor_version
    )
    if image_ids is not None:
        wanted = set(image_ids)
        if not wanted:
            return {}
        # Filtered here, not with IN (...): the list may exceed SQLite's variable limit.
        return {
            row.image_id: _assessment(row)
            for row in session.scalars(stmt)
            if row.image_id in wanted
        }
    return {row.image_id: _assessment(row) for row in session.scalars(stmt)}


def save_assessments(
    session: Session, model: str, assessor_version: str, assessed: Iterable[AssessedImage]
) -> None:
    """Store assessments, replacing earlier ones of the same model and version."""
    now = utcnow()
    for item in assessed:
        session.merge(
            ImageAssessment(
                image_id=item.target.image_id,
                model=model,
                assessor_version=assessor_version,
                watermark=item.assessment.watermark,
                obscured=item.assessment.obscured,
                quality=item.assessment.quality,
                reason=item.assessment.reason or None,
                assessed_at=now,
            )
        )


def _assessment(row: ImageAssessment) -> Assessment:
    return Assessment(
        watermark=row.watermark, obscured=row.obscured, quality=row.quality, reason=row.reason or ""
    )


def _ask(
    session: Session,
    assessor: ImageModel[Assessment],
    todo: Sequence[AssessTarget],
    report: AssessmentReport,
    settings: AiDuplicateSettings,
) -> int:
    """Ask about `todo` in waves of `concurrency` pictures; store each wave's assessments.
    Returns how many pictures were asked about."""

    def save(answered: list[Answered[AssessTarget, Assessment]]) -> None:
        with session.begin():
            save_assessments(
                session,
                settings.model,
                report.assessor_version,
                (AssessedImage(item.item, item.result) for item in answered),
            )

    run = ask_in_waves(
        assessor,
        todo,
        path_of=lambda target: target.path,
        save=save,
        concurrency=settings.concurrency,
        max_image_size=settings.max_image_size,
        action="assess",
    )
    report.assessed.extend(AssessedImage(item.item, item.result) for item in run.answered)
    report.failed.extend(
        FailedImage(item.item, item.message, unreadable=item.unreadable) for item in run.failed
    )
    report.stopped = run.stopped
    return run.sent
