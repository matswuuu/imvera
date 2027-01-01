"""Incremental indexing: scan roots, detect changes, hash and analyze, record in the catalog.

A scan is planned first (filesystem walk + comparison with the catalog, no writes) and then
applied. `--dry-run` stops after planning. Files whose size and mtime are unchanged are
skipped, unless an earlier analysis of their content failed or is incomplete, or its
perceptual hashes were computed differently from how the current settings compute them, so
re-running a scan is cheap and idempotent.

Applying works in batches. Hashing and image analysis run with no transaction open; only
the short read and write steps of each batch hold the catalog lock, so other imvera
commands are not blocked while images decode.
"""

import itertools
import logging
import os
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import NamedTuple, cast

from sqlalchemy import ColumnElement, Table, and_, bindparam, or_, select, update
from sqlalchemy.orm import Session

from imvera.catalog.analysis import ContentAnalysis, analyze_pixels, read_exif_batch
from imvera.catalog.schema import File, FileStatus, Image
from imvera.config import Settings
from imvera.errors import ImveraError
from imvera.hashing import border_trim, perceptual_params, sha256_file
from imvera.metadata import ExifData, ExifTool
from imvera.scanner import WalkError, walk
from imvera.storage import utcnow

logger = logging.getLogger(__name__)

_UPDATE_CHUNK = 500
MAX_ANALYSIS_ATTEMPTS = 3
"""Failed analyses are retried by later scans until they have failed this many times in a
row (a damaged file fails forever; a busy NAS or a killed exiftool does not)."""
_MIN_EXIF_CHUNK = 16
_CHANGED_DURING_INDEXING = "changed while being indexed; the next scan retries it"


class ScanRootError(ImveraError):
    pass


class ChangeKind(StrEnum):
    NEW = "new"
    MODIFIED = "modified"
    RETRY = "retry"
    """Unchanged, but the earlier analysis of its content failed (fewer than
    `MAX_ANALYSIS_ATTEMPTS` times) or EXIF was never read."""
    FORCED = "forced"
    """Unchanged, but re-analysis was requested (`--force`)."""
    REHASH = "rehash"
    """Unchanged, but its perceptual hashes were computed by an older version or with other
    settings (`hashing.perceptual`), so they are not comparable with current ones."""


@dataclass(frozen=True, slots=True)
class PlannedFile:
    path: str
    size: int
    mtime_ns: int
    device: int
    inode: int
    change: ChangeKind


@dataclass(frozen=True, slots=True)
class Relink:
    """A file whose bytes are unchanged but whose device/inode numbers are not."""

    path: str
    device: int
    inode: int


@dataclass(frozen=True, slots=True)
class FileFailure:
    path: str
    message: str


@dataclass(frozen=True, slots=True)
class ContentChange:
    """An already cataloged file now holds different content (it was edited or replaced)."""

    path: str
    old_image_id: int
    new_image_id: int


type ContentChangeHook = Callable[[Session, Sequence[ContentChange]], None]
"""Runs inside the transaction that records the changes, so both commit together."""


@dataclass(slots=True)
class ScanPlan:
    roots: tuple[Path, ...]
    to_index: list[PlannedFile]
    reappeared: list[str]
    """Marked missing before, back with the same size and mtime: only their status changes."""
    missing: list[str]
    """Present before, not found now: they will be marked missing (never removed)."""
    relinked: list[Relink]
    unchanged: int
    walk_errors: list[WalkError]


@dataclass(slots=True)
class ScanReport:
    dry_run: bool
    roots: list[str]
    to_index: list[PlannedFile]
    reappeared: list[str]
    missing: list[str]
    unchanged: int
    walk_errors: list[WalkError]
    indexed: int = 0
    known_content: int = 0
    """Indexed files whose content was already cataloged (copies, moves, renames)."""
    content_changes: list[ContentChange] = field(default_factory=list[ContentChange])
    failures: list[FileFailure] = field(default_factory=list[FileFailure])

    @classmethod
    def from_plan(cls, plan: ScanPlan, *, dry_run: bool) -> ScanReport:
        return cls(
            dry_run=dry_run,
            roots=[str(root) for root in plan.roots],
            to_index=plan.to_index,
            reappeared=plan.reappeared,
            missing=plan.missing,
            unchanged=plan.unchanged,
            walk_errors=plan.walk_errors,
        )

    def count(self, change: ChangeKind) -> int:
        return sum(1 for planned in self.to_index if planned.change is change)


class _KnownFile(NamedTuple):
    size: int
    mtime_ns: int
    device: int
    inode: int
    status: FileStatus
    incomplete: bool
    outdated: bool


class _ImageState(NamedTuple):
    pixels_failed: bool
    exif_incomplete: bool
    hashes_outdated: bool


class _Job(NamedTuple):
    """Analysis to run for one content, on one of its files."""

    planned: PlannedFile
    pixels: bool
    exif: bool


def resolve_roots(roots: Sequence[Path]) -> tuple[Path, ...]:
    """Absolute, symlink-free roots, without duplicates. A missing root is an error."""
    resolved: dict[Path, None] = {}
    for root in roots:
        try:
            resolved[root.expanduser().resolve(strict=True)] = None
        except OSError as exc:
            msg = f"Scan root not found or not accessible: {root} ({exc.strerror or exc})"
            raise ScanRootError(msg) from exc
    return tuple(resolved)


class Indexer:
    def __init__(
        self, settings: Settings, *, on_content_changed: ContentChangeHook | None = None
    ) -> None:
        self._settings = settings
        self._on_content_changed = on_content_changed
        self._trim = border_trim(settings.hashing.perceptual)
        self._perceptual_params = perceptual_params(self._trim)
        self._exiftool: ExifTool | None = None
        # Never index imvera's own trash, even when it lies inside a scan root.
        trash = settings.trash.path
        self._skip_dirs = frozenset({str(trash), str(trash.resolve())})

    def plan(
        self,
        session: Session,
        roots: Sequence[Path],
        *,
        force: bool = False,
        allow_empty_roots: bool = False,
    ) -> ScanPlan:
        """Walk `roots` and compare against the catalog. Reads only.

        A root that yields no images while the catalog has present files under it is
        refused (an unmounted drive looks like an empty directory) unless
        `allow_empty_roots` is set.
        """
        resolved = resolve_roots(roots)
        walk_errors: list[WalkError] = []
        found: dict[str, PlannedFile] = {}
        found_per_root: dict[Path, int] = {}
        for root in resolved:
            before = len(found)
            for hit in walk(
                root, self._settings.scanner, walk_errors.append, skip_dirs=self._skip_dirs
            ):
                found[hit.path] = PlannedFile(
                    hit.path, hit.size, hit.mtime_ns, hit.device, hit.inode, ChangeKind.NEW
                )
            found_per_root[root] = len(found) - before

        known: dict[str, _KnownFile] = {}
        with session.begin():
            for root in resolved:
                under_root = _known_files_under(
                    session, root, self._incomplete_condition(), self._outdated_condition()
                )
                present = sum(1 for row in under_root.values() if row.status is FileStatus.PRESENT)
                unreadable = any(error.path == str(root) for error in walk_errors)
                if (
                    present
                    and not found_per_root[root]
                    and not unreadable
                    and not allow_empty_roots
                ):
                    msg = (
                        f"No images found under {root}, but the catalog has {present} files "
                        "there. Is the drive mounted? Pass --allow-empty-root to mark them "
                        "all missing."
                    )
                    raise ScanRootError(msg)
                known.update(under_root)

        to_index: list[PlannedFile] = []
        reappeared: list[str] = []
        relinked: list[Relink] = []
        unchanged = 0
        for path, item in found.items():
            row = known.get(path)
            if row is None:
                change = ChangeKind.NEW
            elif row.size != item.size or row.mtime_ns != item.mtime_ns:
                change = ChangeKind.MODIFIED
            elif force:
                change = ChangeKind.FORCED
            elif row.incomplete:
                change = ChangeKind.RETRY
            elif row.outdated:
                change = ChangeKind.REHASH
            else:
                if row.status is not FileStatus.PRESENT:
                    reappeared.append(path)
                else:
                    unchanged += 1
                if (row.device, row.inode) != (item.device, item.inode):
                    relinked.append(Relink(path, item.device, item.inode))
                continue
            to_index.append(replace(item, change=change))

        # Files in directories the walk could not read are not known to be gone.
        unreadable_paths = {error.path for error in walk_errors}
        unreadable_dirs = tuple(path.rstrip("/") + "/" for path in unreadable_paths)
        missing = sorted(
            path
            for path, row in known.items()
            if row.status is FileStatus.PRESENT
            and path not in found
            and path not in unreadable_paths
            and not path.startswith(unreadable_dirs)
        )
        return ScanPlan(resolved, to_index, reappeared, missing, relinked, unchanged, walk_errors)

    def apply(self, session: Session, plan: ScanPlan) -> ScanReport:
        """Record `plan` in the catalog. Each batch commits on its own."""
        report = ScanReport.from_plan(plan, dry_run=False)
        if plan.to_index:
            self._get_exiftool()  # fail before writing anything if exiftool is missing
        with session.begin():
            _update_statuses(session, plan, utcnow())
        if not plan.to_index:
            return report

        batch_size = self._settings.catalog.batch_size
        total = len(plan.to_index)
        workers = self._settings.catalog.worker_count()
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="imvera-index") as pool:
            batches = itertools.batched(plan.to_index, batch_size, strict=False)
            for done, batch in enumerate(batches, start=1):
                self._index_batch(session, pool, batch, report)
                session.expunge_all()
                logger.info("Indexed %d/%d files", min(done * batch_size, total), total)
        return report

    def _index_batch(
        self,
        session: Session,
        pool: Executor,
        batch: Sequence[PlannedFile],
        report: ScanReport,
    ) -> None:
        # 1. Hash, with no transaction open.
        hash_one = partial(_hash_file, chunk_size=self._settings.hashing.chunk_size)
        hashed: list[tuple[PlannedFile, str]] = []
        for planned, outcome in zip(batch, pool.map(hash_one, batch), strict=True):
            if isinstance(outcome, FileFailure):
                _fail(report, outcome)
            else:
                hashed.append((planned, outcome))
        if not hashed:
            return
        digests = {digest for _, digest in hashed}

        # 2. Short read: which contents are cataloged, and what their analysis still lacks.
        with session.begin():
            states = self._image_states(session, digests)
        jobs = self._plan_jobs(hashed, states)

        # 3. Analyze, with no transaction open; then drop results for files that changed.
        analyses = self._analyze(pool, jobs.values())
        stale = {digest for digest, job in jobs.items() if _changed_since(job.planned)}

        # 4. Short write. Re-read the images: another process may have added some meanwhile.
        with session.begin():
            self._record(session, hashed, jobs, analyses, stale, states, report)

    def _image_states(self, session: Session, digests: set[str]) -> dict[str, _ImageState]:
        """Mirrors `_incomplete_condition` and `_outdated_condition`, per part."""
        read_exif = self._settings.metadata.read_exif
        stmt = select(
            Image.sha256,
            Image.pixel_error,
            Image.exif_error,
            Image.exif_read_at,
            Image.analysis_failures,
            Image.perceptual_params,
        ).where(Image.sha256.in_(digests))
        states: dict[str, _ImageState] = {}
        for sha256, pixel_error, exif_error, exif_read_at, failures, params in session.execute(
            stmt
        ):
            may_retry = failures < MAX_ANALYSIS_ATTEMPTS
            never_read = exif_read_at is None and exif_error is None
            states[sha256] = _ImageState(
                pixels_failed=pixel_error is not None and may_retry,
                exif_incomplete=read_exif
                and ((exif_error is not None and may_retry) or never_read),
                hashes_outdated=pixel_error is None and params != self._perceptual_params,
            )
        return states

    def _plan_jobs(
        self, hashed: Sequence[tuple[PlannedFile, str]], states: dict[str, _ImageState]
    ) -> dict[str, _Job]:
        """One job per content that needs analysis, run on its first file in the batch."""
        read_exif = self._settings.metadata.read_exif
        jobs: dict[str, _Job] = {}
        for planned, digest in hashed:
            state = states.get(digest)
            forced = planned.change is ChangeKind.FORCED
            pixels = state is None or forced or state.pixels_failed or state.hashes_outdated
            exif = read_exif and (state is None or forced or state.exif_incomplete)
            if (job := jobs.get(digest)) is not None:
                jobs[digest] = job._replace(pixels=job.pixels or pixels, exif=job.exif or exif)
            elif pixels or exif:
                jobs[digest] = _Job(planned, pixels, exif)
        return jobs

    def _record(
        self,
        session: Session,
        hashed: Sequence[tuple[PlannedFile, str]],
        jobs: dict[str, _Job],
        analyses: dict[str, ContentAnalysis],
        stale: set[str],
        states: dict[str, _ImageState],
        report: ScanReport,
    ) -> None:
        now = utcnow()
        digests = {digest for _, digest in hashed}
        images = {
            image.sha256: image
            for image in session.scalars(select(Image).where(Image.sha256.in_(digests)))
        }
        created: set[str] = set()
        for digest, job in jobs.items():
            if digest in stale:
                continue
            image = images.get(digest)
            if image is None:
                image = Image(
                    sha256=digest, size_bytes=job.planned.size, analysis_failures=0, created_at=now
                )
                session.add(image)
                images[digest] = image
                created.add(digest)
            _apply_analysis(image, analyses[job.planned.path], self._perceptual_params, now)

        paths = [planned.path for planned, _ in hashed]
        existing = {
            row.path: row for row in session.scalars(select(File).where(File.path.in_(paths)))
        }
        relinked: list[tuple[File, int]] = []
        for planned, digest in hashed:
            image = images.get(digest)
            analyzed_file_changed = digest in stale and jobs[digest].planned.path == planned.path
            if image is None or analyzed_file_changed:
                _fail(report, FileFailure(planned.path, _CHANGED_DURING_INDEXING))
                continue
            row = existing.get(planned.path)
            if row is None:
                row = File(path=planned.path, first_seen_at=now)
                session.add(row)
            elif digest in created or row.image_id != image.id:
                relinked.append((row, row.image_id))
            row.image = image
            row.size_bytes = planned.size
            row.mtime_ns = planned.mtime_ns
            row.device = planned.device
            row.inode = planned.inode
            row.status = FileStatus.PRESENT
            row.missing_since = None
            row.indexed_at = now
            report.indexed += 1
            if digest in states:
                report.known_content += 1

        session.flush()  # assigns ids to new images
        changes = [
            ContentChange(row.path, old_image_id, row.image_id)
            for row, old_image_id in relinked
            if row.image_id != old_image_id
        ]
        if changes:
            report.content_changes.extend(changes)
            if self._on_content_changed is not None:
                self._on_content_changed(session, changes)

    def _analyze(self, pool: Executor, jobs: Iterable[_Job]) -> dict[str, ContentAnalysis]:
        jobs = list(jobs)
        if not jobs:
            return {}
        pixel_futures = {
            job.planned.path: pool.submit(analyze_pixels, job.planned.path, self._trim)
            for job in jobs
            if job.pixels
        }
        exif_paths = [job.planned.path for job in jobs if job.exif]
        exif: dict[str, ExifData | str] = {}
        exiftool = self._get_exiftool()
        if exiftool is not None and exif_paths:
            # Spread files over several exiftool processes; each one is single-threaded.
            workers = self._settings.catalog.worker_count()
            parts = max(1, min(workers, len(exif_paths) // _MIN_EXIF_CHUNK))
            chunk_size = -(-len(exif_paths) // parts)
            exif_futures = [
                pool.submit(read_exif_batch, exiftool, chunk)
                for chunk in itertools.batched(exif_paths, chunk_size, strict=False)
            ]
            for future in exif_futures:
                exif.update(future.result())
        return {
            job.planned.path: ContentAnalysis(
                pixels=pixel_futures[job.planned.path].result() if job.pixels else None,
                exif=exif.get(job.planned.path) if job.exif else None,
            )
            for job in jobs
        }

    def _incomplete_condition(self) -> ColumnElement[bool]:
        """SQL for "this image's analysis should be retried"; mirrors `_image_states`."""
        read_exif = self._settings.metadata.read_exif
        failed: ColumnElement[bool] = Image.pixel_error.is_not(None)
        if read_exif:
            failed = or_(failed, Image.exif_error.is_not(None))
        condition = and_(failed, Image.analysis_failures < MAX_ANALYSIS_ATTEMPTS)
        if read_exif:
            never_read = and_(Image.exif_read_at.is_(None), Image.exif_error.is_(None))
            condition = or_(condition, never_read)
        return condition

    def _outdated_condition(self) -> ColumnElement[bool]:
        """SQL for "this image's perceptual hashes need recomputing"; mirrors `_image_states`.

        Images whose decoding fails are left alone; `_incomplete_condition` covers them.
        """
        return and_(
            Image.pixel_error.is_(None),
            or_(
                Image.perceptual_params.is_(None),
                Image.perceptual_params != self._perceptual_params,
            ),
        )

    def _get_exiftool(self) -> ExifTool | None:
        if not self._settings.metadata.read_exif:
            return None
        if self._exiftool is None:
            self._exiftool = ExifTool(self._settings.metadata.exiftool)
        return self._exiftool


def _known_files_under(
    session: Session,
    root: Path,
    incomplete: ColumnElement[bool],
    outdated: ColumnElement[bool],
) -> dict[str, _KnownFile]:
    root_text = str(root)
    prefix = root_text.rstrip("/") + "/"
    # Range scan on the unique path index: every string starting with "<root>/" sorts
    # between "<root>/" and "<root>0" ("0" is the character after "/").
    stmt = (
        select(
            File.path,
            File.size_bytes,
            File.mtime_ns,
            File.device,
            File.inode,
            File.status,
            incomplete,
            outdated,
        )
        .join(Image, File.image_id == Image.id)
        .where(
            or_(File.path == root_text, and_(File.path >= prefix, File.path < prefix[:-1] + "0"))
        )
    )
    return {
        path: _KnownFile(
            size, mtime_ns, device, inode, status, bool(is_incomplete), bool(is_outdated)
        )
        for path, size, mtime_ns, device, inode, status, is_incomplete, is_outdated in (
            session.execute(stmt)
        )
    }


def _update_statuses(session: Session, plan: ScanPlan, now: datetime) -> None:
    for chunk in itertools.batched(plan.missing, _UPDATE_CHUNK, strict=False):
        session.execute(
            update(File)
            .where(File.path.in_(chunk))
            .values(status=FileStatus.MISSING, missing_since=now)
            .execution_options(synchronize_session=False)
        )
    for chunk in itertools.batched(plan.reappeared, _UPDATE_CHUNK, strict=False):
        session.execute(
            update(File)
            .where(File.path.in_(chunk))
            .values(status=FileStatus.PRESENT, missing_since=None)
            .execution_options(synchronize_session=False)
        )
    if plan.relinked:
        table = cast("Table", File.__table__)
        session.connection().execute(
            update(table)
            .where(table.c.path == bindparam("b_path"))
            .values(device=bindparam("b_device"), inode=bindparam("b_inode")),
            [{"b_path": r.path, "b_device": r.device, "b_inode": r.inode} for r in plan.relinked],
        )


def _hash_file(planned: PlannedFile, chunk_size: int) -> str | FileFailure:
    try:
        digest = sha256_file(planned.path, chunk_size)
    except OSError as exc:
        return FileFailure(planned.path, f"cannot read: {exc.strerror or exc}")
    if _changed_since(planned):
        return FileFailure(planned.path, _CHANGED_DURING_INDEXING)
    return digest


def _changed_since(planned: PlannedFile) -> bool:
    """True if the file is gone or its size or mtime differ from when it was planned."""
    try:
        current = os.stat(planned.path)  # noqa: PTH116 - plain str paths on the hot path
    except OSError:
        return True
    return current.st_size != planned.size or current.st_mtime_ns != planned.mtime_ns


def _fail(report: ScanReport, failure: FileFailure) -> None:
    logger.warning("Skipping %s: %s", failure.path, failure.message)
    report.failures.append(failure)


def _apply_analysis(
    image: Image, analysis: ContentAnalysis, hash_params: str, now: datetime
) -> None:
    """Store fresh results. A part that failed keeps its earlier results (the bytes are the
    same, so they are still valid) and records the error, so the next scan retries it."""
    pixels = analysis.pixels
    if pixels is not None:
        if pixels.properties is not None:
            image.format = pixels.properties.format
            image.width = pixels.properties.width
            image.height = pixels.properties.height
            image.orientation = pixels.properties.orientation
        if pixels.hashes is not None:
            image.phash = pixels.hashes.phash
            image.dhash = pixels.hashes.dhash
            image.phash_mirror = pixels.hashes.phash_mirror
            image.dhash_mirror = pixels.hashes.dhash_mirror
            image.perceptual_params = hash_params
        image.pixel_error = pixels.error

    exif = analysis.exif
    if isinstance(exif, ExifData):
        image.taken_at = exif.taken_at
        image.camera_make = exif.camera_make
        image.camera_model = exif.camera_model
        image.lens_model = exif.lens_model
        image.exif = exif.tags
        image.exif_read_at = now
        image.exif_error = None
    elif isinstance(exif, str):
        image.exif_error = exif

    failed = (pixels is not None and pixels.error is not None) or isinstance(exif, str)
    image.analysis_failures = image.analysis_failures + 1 if failed else 0
    image.analyzed_at = now
