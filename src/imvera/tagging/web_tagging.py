"""The `web` method of `imvera tag`: search for pictures, and store the tags the results support.

Two stages. First, pictures without a stored result are uploaded to the search engine, and
each result is committed to `web_searches` before anything else happens with it. Then a
language model reads the results of pictures not tagged yet. When the second stage fails or
is repeated (`retag`), no search is paid for twice.

Tags are `image_tags` rows whose source is the search engine, next to manual and other
models' tags, which are never touched; `image_taggings` records each picture done. Pictures
with a manual `character` tag are not searched: a person already said who it is. A vision
model's character tag doesn't count, as correcting those is what the search is for.

Every search counts towards the monthly limit, also one that failed after it was sent. The
limit is checked when a run starts, so don't run several at once. As in `ai_tagging`, no
request holds the SQLite write lock.
"""

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from imvera.config import TaggingSettings
from imvera.storage import Database, utcnow
from imvera.tagging.ai_tagging import (
    FailedImage,
    TaggedImage,
    TagTarget,
    keep_tags,
    save_tags,
    tagged_image_ids,
)
from imvera.tagging.models.base import ImageModel, TagPrediction, loaded
from imvera.tagging.models.batch import (
    Answered,
    Unanswered,
    WaveRun,
    ask_in_waves,
    run_in_waves,
)
from imvera.tagging.models.openai_vision import ModelAnswerError
from imvera.tagging.schema import MANUAL_SOURCE, ImageTag, Tag, WebSearch
from imvera.tagging.web_search import WebClues
from imvera.tagging.web_tagger import WEB_TAGGER_VERSION, WebClueTagger

CHARACTER_NAMESPACE = "character"
_SEARCHES_AT_ONCE = 4


@dataclass(slots=True)
class WebTaggingReport:
    dry_run: bool
    source: str
    """The search engine, recorded as the source of the tags."""
    model: str
    """The language model that reads the results."""
    monthly_limit: int
    targets: int = 0
    manually_tagged: int = 0
    """Pictures skipped because a person tagged the character."""
    already_tagged: int = 0
    searched: int = 0
    """Pictures searched successfully; in a dry run, those it would upload."""
    pending_searches: int = 0
    """Pictures left for a later run (over a limit, or the run stopped)."""
    pending_tagging: int = 0
    """Stored results the model has not read; in a dry run, those it would read."""
    searches_this_month: int = 0
    tagged: list[TaggedImage] = field(default_factory=list[TaggedImage])
    failed: list[FailedImage] = field(default_factory=list[FailedImage])
    stopped: list[str] = field(default_factory=list[str])
    """Why a stage stopped before it was through; empty if none did."""


def run_web_tagging(
    database: Database,
    targets: Sequence[TagTarget],
    *,
    searcher: ImageModel[WebClues],
    tagger: WebClueTagger,
    settings: TaggingSettings,
    limit: int = 0,
    retag: bool = False,
    dry_run: bool = False,
) -> WebTaggingReport:
    """Search for the `targets` (one per image) that have no stored result, at most `limit`
    (0: no cap) and within the monthly limit, and tag those not tagged yet (with `retag`,
    all that have a result). `searcher` and `tagger` are loaded here, only when needed; a
    dry run loads, sends and writes nothing."""
    source = searcher.name
    report = WebTaggingReport(
        dry_run=dry_run,
        source=source,
        model=tagger.connection.model,
        monthly_limit=settings.web.monthly_limit,
        targets=len(targets),
    )
    with database.session() as session:
        plan = _plan(session, targets, limit, report)
        if not dry_run and plan.to_search:
            with loaded(searcher, settings.web.model_dump()):
                plan.stored |= _search(session, searcher, plan.to_search, settings, report)
        to_read = [
            target
            for target in plan.candidates
            if target.image_id in plan.stored and (retag or target.image_id not in plan.done)
        ]
        if dry_run:
            report.searched = len(plan.to_search)
            report.pending_tagging = len(to_read)
        elif to_read:
            tagger.open()
            try:
                _read_results(session, source, tagger, to_read, settings, report)
            finally:
                tagger.close()
    return report


@dataclass(slots=True)
class _Plan:
    candidates: list[TagTarget]
    """The targets no person tagged with a character."""
    done: set[int]
    """Images whose search result was read before."""
    stored: set[int]
    """Images with a search result."""
    to_search: list[TagTarget]


def _plan(
    session: Session, targets: Sequence[TagTarget], limit: int, report: WebTaggingReport
) -> _Plan:
    """What to search, from the catalog; fills in the report's counts of what was there."""
    source = report.source
    with session.begin():
        by_hand = _manually_tagged_ids(session, CHARACTER_NAMESPACE)
        candidates = [target for target in targets if target.image_id not in by_hand]
        done = tagged_image_ids(
            session, source, WEB_TAGGER_VERSION, [target.image_id for target in candidates]
        )
        stored = _searched_ids(session, source)
        report.searches_this_month = _searches_since(session, source, _month_start(utcnow()))
    missing = [target for target in candidates if target.image_id not in stored]
    to_search = missing[: _allowance(report, limit, len(missing))]
    report.manually_tagged = len(targets) - len(candidates)
    report.already_tagged = len(done)
    report.pending_searches = len(missing) - len(to_search)
    return _Plan(candidates, done, stored, to_search)


def _allowance(report: WebTaggingReport, limit: int, wanted: int) -> int:
    """How many searches this run may send."""
    allowed = min(wanted, limit) if limit else wanted
    if report.monthly_limit:
        allowed = min(allowed, max(0, report.monthly_limit - report.searches_this_month))
    return allowed


def _search(
    session: Session,
    searcher: ImageModel[WebClues],
    targets: Sequence[TagTarget],
    settings: TaggingSettings,
    report: WebTaggingReport,
) -> set[int]:
    """Search and store the results. Returns the images that have one now."""

    def save(answered: list[Answered[TagTarget, WebClues]]) -> None:
        _record(
            session, searcher.name, [(a.item.image_id, a.result.model_dump()) for a in answered]
        )

    run = ask_in_waves(
        searcher,
        targets,
        path_of=lambda target: target.path,
        save=save,
        concurrency=_SEARCHES_AT_ONCE,
        max_image_size=settings.web.max_image_size,
        action="search",
    )
    sent = [item.item.image_id for item in run.failed if not item.unreadable]
    _record(session, searcher.name, [(image_id, None) for image_id in sent])
    report.searched = len(run.answered)
    report.searches_this_month += len(run.answered) + len(sent)
    report.pending_searches += len(targets) - run.sent
    _add_failures(report, run)
    return {item.item.image_id for item in run.answered}


def _read_results(
    session: Session,
    source: str,
    tagger: WebClueTagger,
    targets: Sequence[TagTarget],
    settings: TaggingSettings,
    report: WebTaggingReport,
) -> None:
    """Let the model read the stored results, and save the tags."""
    with session.begin():
        clues = _stored_clues(session, source, {target.image_id for target in targets})

    def ask(
        target: TagTarget,
    ) -> Answered[TagTarget, list[TagPrediction]] | Unanswered[TagTarget]:
        try:
            return Answered(target, tagger.tags(clues[target.image_id]))
        except ModelAnswerError as exc:
            return Unanswered(target, str(exc))

    def save(answered: list[Answered[TagTarget, list[TagPrediction]]]) -> None:
        kept = [
            keep_tags(a.item, a.result, settings.min_confidence, settings.max_tags)
            for a in answered
        ]
        with session.begin():
            save_tags(session, source, WEB_TAGGER_VERSION, kept)
        report.tagged.extend(kept)

    run = run_in_waves(
        ask,
        targets,
        path_of=lambda target: target.path,
        save=save,
        concurrency=tagger.connection.concurrency,
        action="read the search result of",
    )
    report.pending_tagging = len(targets) - len(run.answered)
    _add_failures(report, run)


def _add_failures[ResultT](report: WebTaggingReport, run: WaveRun[TagTarget, ResultT]) -> None:
    report.failed.extend(
        FailedImage(item.item, item.message, unreadable=item.unreadable) for item in run.failed
    )
    if run.stopped is not None:
        report.stopped.append(run.stopped)


def _record(
    session: Session, engine: str, searches: Iterable[tuple[int, dict[str, object] | None]]
) -> None:
    now = utcnow()
    with session.begin():
        session.add_all(
            WebSearch(image_id=image_id, engine=engine, searched_at=now, clues=clues)
            for image_id, clues in searches
        )


def _month_start(now: datetime) -> datetime:
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def _searches_since(session: Session, engine: str, start: datetime) -> int:
    stmt = select(func.count()).where(WebSearch.engine == engine, WebSearch.searched_at >= start)
    return session.scalar(stmt) or 0


def _searched_ids(session: Session, engine: str) -> set[int]:
    stmt = select(WebSearch.image_id).where(
        WebSearch.engine == engine, WebSearch.clues.is_not(None)
    )
    return set(session.scalars(stmt))


def _stored_clues(session: Session, engine: str, image_ids: Collection[int]) -> dict[int, WebClues]:
    stmt = select(WebSearch.image_id, WebSearch.clues).where(
        WebSearch.engine == engine, WebSearch.clues.is_not(None)
    )
    # Filtered here, not with IN (...): the list may exceed SQLite's variable limit.
    return {
        image_id: WebClues.model_validate(clues)
        for image_id, clues in session.execute(stmt)
        if image_id in image_ids
    }


def _manually_tagged_ids(session: Session, namespace: str) -> set[int]:
    stmt = (
        select(ImageTag.image_id)
        .join(ImageTag.tag)
        .where(ImageTag.source == MANUAL_SOURCE, Tag.namespace == namespace)
    )
    return set(session.scalars(stmt))
