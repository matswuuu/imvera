"""`imvera duplicates ai-check`: ask a vision model whether similar pairs are the same photo,
and group the pairs it says are.

Candidates are pairs whose perceptual hashes are within `deduplication.ai`'s candidate
distances (looser than near-duplicate detection, so edited copies come up too). Verdicts
attach to image content and are stored per model and judge version in
`ai_duplicate_checks`, so each pair is asked about once. Most similar pairs are asked first;
a pair already joined through other "same" verdicts is not asked at all, since it ends up
in the same group anyway.

"same" verdicts of at least `min_confidence` are joined into `ai` duplicate groups
(connected components, like near-duplicate groups). "similar" shots (another pose or
moment) never group. Nothing here moves or deletes files; removing an ai group's copies
follows `deduplication.auto_remove` and approvals like every other group.

The SQLite write lock is only held for the short write after each wave of requests, never
while pictures are decoded or the model is thinking; an interrupted run keeps the verdicts
of the waves it finished.
"""

import logging
from collections import defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

from imvera.config import DeduplicationSettings
from imvera.deduplication.ai_judge import JudgeError, JudgeUnavailableError, PairJudgement
from imvera.deduplication.near import HashedImage, near_duplicate_pairs
from imvera.deduplication.schema import AiDuplicateCheck, AiVerdict, DuplicateKind
from imvera.deduplication.service import (
    Group,
    PresentFile,
    group_member,
    load_present_files,
    replace_groups,
)
from imvera.hashing import hash_to_int
from imvera.storage import Database, utcnow
from imvera.tagging.models.base import PairModel
from imvera.tagging.models.openai_vision import load_picture

logger = logging.getLogger(__name__)

# Stop when this many requests in a row failed: the server or model is not usable as set up.
MAX_CONSECUTIVE_FAILURES = 5

type PairKey = tuple[int, int]


@dataclass(frozen=True, slots=True)
class CandidatePair:
    image_a: int
    image_b: int
    path_a: str
    """A present file of `image_a`; the one whose picture is sent."""
    path_b: str
    phash_distance: int
    dhash_distance: int
    mirrored: bool

    @property
    def key(self) -> PairKey:
        return (self.image_a, self.image_b)


@dataclass(frozen=True, slots=True)
class CheckedPair:
    pair: CandidatePair
    judgement: PairJudgement


@dataclass(frozen=True, slots=True)
class FailedPair:
    pair: CandidatePair
    message: str
    unreadable: bool = False
    """A picture could not be read; the model was not asked."""


@dataclass(slots=True)
class AiCheckReport:
    dry_run: bool
    model: str
    judge_version: str
    min_confidence: float
    candidates: int = 0
    already_checked: int = 0
    """Candidates this model judged in an earlier run."""
    linked: int = 0
    """Candidates not asked about: other "same" verdicts already put them in one group."""
    pending: int = 0
    """Candidates left for a later run (over the limit); in a dry run, those it would ask about."""
    outdated_hashes: int = 0
    """Images left out because `imvera scan` has not re-hashed them with current settings."""
    checked: list[CheckedPair] = field(default_factory=list[CheckedPair])
    failed: list[FailedPair] = field(default_factory=list[FailedPair])
    groups: list[Group] = field(default_factory=list[Group])
    stopped: str | None = None
    """Why the run stopped before asking about every pair it meant to; None if it didn't."""

    def verdict_count(self, verdict: AiVerdict) -> int:
        return sum(1 for checked in self.checked if checked.judgement.verdict is verdict)


def run_ai_check(
    database: Database,
    settings: DeduplicationSettings,
    *,
    perceptual_params: str,
    judge_version: str,
    judge: PairModel[PairJudgement] | None,
    limit: int | None = None,
    dry_run: bool = False,
) -> AiCheckReport:
    """Ask `judge` about candidate pairs it has no verdict on, store the verdicts, and
    replace the stored ai groups. `judge` must be loaded; it may be None in a dry run,
    which asks nothing and writes nothing.

    `limit` caps the new pairs asked about (None: `settings.ai.max_pairs`; 0: no cap).
    """
    ai = settings.ai
    report = AiCheckReport(
        dry_run=dry_run,
        model=ai.model,
        judge_version=judge_version,
        min_confidence=ai.min_confidence,
    )
    with database.session() as session:
        with session.begin():
            files = load_present_files(session)
            verdicts = load_verdicts(session, ai.model, judge_version)
        pairs, report.outdated_hashes = candidate_pairs(
            files, settings, perceptual_params=perceptual_params
        )
        report.candidates = len(pairs)
        todo = [pair for pair in pairs if pair.key not in verdicts]
        report.already_checked = len(pairs) - len(todo)

        links = _UnionFind()
        for key, judgement in verdicts.items():
            if _joins(judgement, ai.min_confidence):
                links.union(*key)

        cap = ai.max_pairs if limit is None else limit
        if dry_run or judge is None:
            report.pending = sum(1 for pair in todo if not links.connected(*pair.key))
            if cap:
                report.pending = min(report.pending, cap)
        else:
            _ask(session, judge, todo, links, verdicts, report, settings, cap)

        report.groups = ai_groups(files, verdicts, ai.min_confidence)
        if not dry_run:
            with session.begin():
                replace_groups(session, [DuplicateKind.AI], report.groups)
    return report


def candidate_pairs(
    files: Iterable[PresentFile], settings: DeduplicationSettings, *, perceptual_params: str
) -> tuple[list[CandidatePair], int]:
    """Pairs of images within the candidate distances, most similar first, and the number
    of images skipped because their hashes were computed differently. Pure computation."""
    first_file: dict[int, PresentFile] = {}
    for present in files:
        first_file.setdefault(present.image_id, present)
    hashed = {
        image_id: present
        for image_id, present in first_file.items()
        if present.phash is not None and present.dhash is not None
    }
    current = [
        HashedImage(
            image_id,
            hash_to_int(present.phash),
            hash_to_int(present.dhash),
            None if present.phash_mirror is None else hash_to_int(present.phash_mirror),
            None if present.dhash_mirror is None else hash_to_int(present.dhash_mirror),
        )
        for image_id, present in sorted(hashed.items())
        if present.perceptual_params == perceptual_params
        and present.phash is not None
        and present.dhash is not None
    ]
    pairs = near_duplicate_pairs(
        current,
        phash_max_distance=settings.ai.candidate_phash_max_distance,
        dhash_max_distance=settings.ai.candidate_dhash_max_distance,
        match_mirrored=settings.near.match_mirrored,
    )
    candidates = [
        CandidatePair(
            image_a=pair.image_a,
            image_b=pair.image_b,
            path_a=first_file[pair.image_a].path,
            path_b=first_file[pair.image_b].path,
            phash_distance=pair.phash_distance,
            dhash_distance=pair.dhash_distance,
            mirrored=pair.mirrored,
        )
        for pair in pairs
    ]
    return candidates, len(hashed) - len(current)


def load_verdicts(session: Session, model: str, judge_version: str) -> dict[PairKey, PairJudgement]:
    """Every stored verdict of `model` with this judge version, by (image_a, image_b)."""
    stmt = select(AiDuplicateCheck).where(
        AiDuplicateCheck.model == model, AiDuplicateCheck.judge_version == judge_version
    )
    return {
        (row.image_a_id, row.image_b_id): PairJudgement(
            row.verdict, row.confidence, row.reason or ""
        )
        for row in session.scalars(stmt)
    }


def save_verdicts(
    session: Session, model: str, judge_version: str, checked: Iterable[CheckedPair]
) -> None:
    """Store verdicts, replacing earlier ones of the same model and version for the pairs."""
    now = utcnow()
    for item in checked:
        session.merge(
            AiDuplicateCheck(
                image_a_id=item.pair.image_a,
                image_b_id=item.pair.image_b,
                model=model,
                judge_version=judge_version,
                verdict=item.judgement.verdict,
                confidence=item.judgement.confidence,
                reason=item.judgement.reason or None,
                checked_at=now,
            )
        )


def ai_groups(
    files: Iterable[PresentFile], verdicts: dict[PairKey, PairJudgement], min_confidence: float
) -> list[Group]:
    """Groups of present images joined by "same" verdicts of at least `min_confidence`.
    Members are every present file of each image. Pure computation."""
    by_image: dict[int, list[PresentFile]] = defaultdict(list)
    for present in files:
        by_image[present.image_id].append(present)
    links = _UnionFind()
    for (image_a, image_b), judgement in verdicts.items():
        if image_a in by_image and image_b in by_image and _joins(judgement, min_confidence):
            links.union(image_a, image_b)

    components: dict[int, list[int]] = defaultdict(list)
    for image_id in sorted(by_image):
        if links.known(image_id):
            components[links.find(image_id)].append(image_id)
    return [
        Group(
            kind=DuplicateKind.AI,
            members=[
                group_member(present)
                for image_id in image_ids
                for present in sorted(by_image[image_id], key=lambda f: f.path)
            ],
        )
        for image_ids in sorted(components.values())
        if len(image_ids) > 1
    ]


def _ask(
    session: Session,
    judge: PairModel[PairJudgement],
    todo: Sequence[CandidatePair],
    links: _UnionFind,
    verdicts: dict[PairKey, PairJudgement],
    report: AiCheckReport,
    settings: DeduplicationSettings,
    cap: int,
) -> None:
    """Ask about `todo` in waves of `concurrency` pairs; store each wave's verdicts."""
    ai = settings.ai
    asked = 0
    consecutive_failures = 0
    index = 0
    with ThreadPoolExecutor(max_workers=ai.concurrency, thread_name_prefix="ai-check") as pool:
        while index < len(todo):
            wave: list[CandidatePair] = []
            while index < len(todo) and len(wave) < ai.concurrency and not (cap and asked >= cap):
                pair = todo[index]
                index += 1
                if links.connected(*pair.key):
                    report.linked += 1
                else:
                    wave.append(pair)
                    asked += 1
            if not wave:
                break
            futures = [pool.submit(_judge, judge, pair, ai.max_image_size) for pair in wave]
            results: list[CheckedPair | FailedPair] = []
            for future in futures:
                try:
                    results.append(future.result())
                except JudgeUnavailableError as exc:
                    report.stopped = str(exc)
            checked = [result for result in results if isinstance(result, CheckedPair)]
            with session.begin():
                save_verdicts(session, ai.model, report.judge_version, checked)
            for result in results:
                if isinstance(result, CheckedPair):
                    consecutive_failures = 0
                    report.checked.append(result)
                    verdicts[result.pair.key] = result.judgement
                    if _joins(result.judgement, ai.min_confidence):
                        links.union(*result.pair.key)
                else:
                    report.failed.append(result)
                    logger.warning(
                        "Cannot check %s / %s: %s",
                        result.pair.path_a,
                        result.pair.path_b,
                        result.message,
                    )
                    if not result.unreadable:
                        consecutive_failures += 1
            if report.stopped is None and consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                report.stopped = (
                    f"{consecutive_failures} requests in a row failed; last error: "
                    f"{report.failed[-1].message}"
                )
            if report.stopped is not None:
                break
    report.pending = sum(1 for pair in todo[index:] if not links.connected(*pair.key))


def _judge(
    judge: PairModel[PairJudgement], pair: CandidatePair, max_size: int
) -> CheckedPair | FailedPair:
    """Runs in a worker thread. JudgeUnavailableError propagates: it stops the run."""
    pictures: list[Image.Image] = []
    for path in (pair.path_a, pair.path_b):
        try:
            pictures.append(load_picture(path, max_size))
        # Damaged files raise all sorts of decoder errors; report and go on.
        except Exception as exc:
            logger.debug("Cannot decode %s", path, exc_info=True)
            message = f"cannot read {path}: {type(exc).__name__}: {exc}"
            return FailedPair(pair, message, unreadable=True)
    try:
        return CheckedPair(pair, judge.process((pictures[0], pictures[1])))
    except JudgeError as exc:
        return FailedPair(pair, str(exc))


def _joins(judgement: PairJudgement, min_confidence: float) -> bool:
    return judgement.verdict is AiVerdict.SAME and judgement.confidence >= min_confidence


class _UnionFind:
    def __init__(self) -> None:
        self._parents: dict[int, int] = {}

    def known(self, item: int) -> bool:
        return item in self._parents

    def find(self, item: int) -> int:
        parents = self._parents
        parents.setdefault(item, item)
        while parents[item] != item:
            parents[item] = parents[parents[item]]
            item = parents[item]
        return item

    def union(self, one: int, other: int) -> None:
        root_a, root_b = self.find(one), self.find(other)
        if root_a != root_b:
            self._parents[max(root_a, root_b)] = min(root_a, root_b)

    def connected(self, one: int, other: int) -> bool:
        if one not in self._parents or other not in self._parents:
            return False
        return self.find(one) == self.find(other)
