"""Move files to the trash, restore them, and purge them after the retention period.

Every move or deletion checks the file's SHA-256, writes an `audit_log` row, and updates
the file's catalog status. Files are hashed with no transaction open; each file's catalog
update is its own short transaction.
"""

import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from sqlalchemy import exists, select
from sqlalchemy.orm import Session

from imvera.catalog import File, FileStatus, catalog_path_candidates
from imvera.config import TrashSettings
from imvera.storage import utcnow
from imvera.trash.files import (
    FileOperationError,
    check_regular_file,
    delete_verified,
    move_verified,
    remove_empty_dir,
)
from imvera.trash.schema import AuditAction, AuditLogEntry, TrashItem, TrashStatus

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TrashRequest:
    """A file to move to the trash, and the copy of its picture that stays."""

    file_id: int
    image_id: int
    path: str
    sha256: str
    keeper_image_id: int
    keeper_path: str
    keeper_size_bytes: int
    reason: str


@dataclass(frozen=True, slots=True)
class PurgeCheck:
    item: TrashItem
    blocked: str | None
    """Why the item must not be purged yet; None if it may be."""


class Trash:
    def __init__(self, settings: TrashSettings, *, chunk_size: int) -> None:
        self.directory = settings.path
        self.retention = settings.retention
        self._chunk_size = chunk_size

    def move(self, session: Session, request: TrashRequest) -> TrashItem:
        """Move one file into the trash and record it. Raises `FileOperationError` (the file
        stays where it was) when the file or its keeper is not as the catalog says."""
        source = Path(request.path)
        _check_keeper(Path(request.keeper_path), request.keeper_size_bytes)
        destination = self.directory / uuid.uuid4().hex / source.name
        moved = move_verified(source, destination, request.sha256, self._chunk_size)
        now = utcnow()
        try:
            with session.begin():
                item = TrashItem(
                    file_id=request.file_id,
                    image_id=request.image_id,
                    original_path=request.path,
                    trash_path=str(destination),
                    sha256=request.sha256,
                    size_bytes=destination.stat().st_size,
                    keeper_image_id=request.keeper_image_id,
                    reason=request.reason,
                    status=TrashStatus.TRASHED,
                    trashed_at=now,
                    purge_after=now + self.retention,
                )
                session.add(item)
                session.add(
                    _audit(
                        AuditAction.TRASH,
                        now,
                        request.file_id,
                        request.path,
                        str(destination),
                        moved.sha256_before,
                        moved.sha256_after,
                        request.reason,
                    )
                )
                file = session.get_one(File, request.file_id)
                file.status = FileStatus.TRASHED
                file.missing_since = None
        except BaseException:
            # Not recorded: put the file back rather than leave it untracked in the trash.
            try:
                move_verified(destination, source, request.sha256, self._chunk_size)
                remove_empty_dir(destination.parent)
            except FileOperationError:
                logger.exception(
                    "Could not record or undo moving %s to %s; move it back by hand",
                    source,
                    destination,
                )
            raise
        return item

    def restore(self, session: Session, item: TrashItem) -> None:
        """Move a trashed file back to where it was. Raises `FileOperationError` if
        something else is there now."""
        if item.status is not TrashStatus.TRASHED:
            msg = f"{item.original_path} is not in the trash ({item.status.value})"
            raise FileOperationError(msg)
        source = Path(item.trash_path)
        destination = Path(item.original_path)
        moved = move_verified(source, destination, item.sha256, self._chunk_size)
        remove_empty_dir(source.parent)
        info = destination.stat()
        now = utcnow()
        with session.begin():
            tracked = session.get_one(TrashItem, item.id)
            tracked.status = TrashStatus.RESTORED
            tracked.closed_at = now
            session.add(
                _audit(
                    AuditAction.RESTORE,
                    now,
                    item.file_id,
                    item.trash_path,
                    item.original_path,
                    moved.sha256_before,
                    moved.sha256_after,
                    None,
                )
            )
            file = session.get_one(File, item.file_id)
            # Unless a scan has since seen other content at this path, the row describes
            # the restored file again; otherwise the next scan sorts it out.
            if file.image_id == item.image_id and file.path == item.original_path:
                file.status = FileStatus.PRESENT
                file.missing_since = None
                file.device = info.st_dev
                file.inode = info.st_ino
        item.status = TrashStatus.RESTORED
        item.closed_at = now

    def purge(self, session: Session, item: TrashItem) -> None:
        """Delete a trashed file for good. Call `purge_checks` first."""
        path = Path(item.trash_path)
        now = utcnow()
        detail = None
        digest: str = item.sha256
        if path.exists() or path.is_symlink():
            digest = delete_verified(path, item.sha256, self._chunk_size)
        else:
            detail = "was already gone from the trash"
            logger.warning("%s was already gone from the trash", path)
        remove_empty_dir(path.parent)
        with session.begin():
            tracked = session.get_one(TrashItem, item.id)
            tracked.status = TrashStatus.PURGED
            tracked.closed_at = now
            session.add(
                _audit(
                    AuditAction.PURGE,
                    now,
                    item.file_id,
                    item.trash_path,
                    None,
                    digest,
                    None,
                    detail,
                )
            )
            file = session.get_one(File, item.file_id)
            if file.status is FileStatus.TRASHED and file.image_id == item.image_id:
                file.status = FileStatus.DELETED
        item.status = TrashStatus.PURGED
        item.closed_at = now


def list_items(session: Session, *, include_closed: bool = False) -> list[TrashItem]:
    stmt = select(TrashItem).order_by(TrashItem.trashed_at, TrashItem.id)
    if not include_closed:
        stmt = stmt.where(TrashItem.status == TrashStatus.TRASHED)
    return list(session.scalars(stmt))


def purge_checks(session: Session, now: datetime | None = None) -> list[PurgeCheck]:
    """Trashed items whose retention period is over, each with a reason it must wait, if
    any: an item is only purged while another copy of its picture (its keeper's content)
    is present in the catalog."""
    due = session.scalars(
        select(TrashItem)
        .where(TrashItem.status == TrashStatus.TRASHED, TrashItem.purge_after <= (now or utcnow()))
        .order_by(TrashItem.purge_after, TrashItem.id)
    )
    checks: list[PurgeCheck] = []
    for item in due:
        keeper_present = session.scalar(
            select(
                exists().where(
                    File.image_id == item.keeper_image_id,
                    File.status == FileStatus.PRESENT,
                    File.path != item.original_path,
                )
            )
        )
        blocked = (
            None
            if keeper_present
            else "no other copy of this picture is present in the catalog; restore it with "
            "`imvera restore` or run `imvera scan` if the drive is unmounted"
        )
        checks.append(PurgeCheck(item, blocked))
    return checks


def find_items(
    session: Session, paths: Sequence[Path] = (), ids: Sequence[int] = ()
) -> tuple[list[TrashItem], list[str]]:
    """Trashed items by original path, trash path or id. Returns the items and the queries
    that matched nothing in the trash."""
    items: dict[int, TrashItem] = {}
    unmatched: list[str] = []
    for path in paths:
        candidates = catalog_path_candidates(path)
        found = list(
            session.scalars(
                select(TrashItem).where(
                    TrashItem.status == TrashStatus.TRASHED,
                    TrashItem.original_path.in_(candidates) | TrashItem.trash_path.in_(candidates),
                )
            )
        )
        if not found:
            unmatched.append(str(path))
        items.update((item.id, item) for item in found)
    for item_id in ids:
        item = session.get(TrashItem, item_id)
        if item is None or item.status is not TrashStatus.TRASHED:
            unmatched.append(f"#{item_id}")
        else:
            items[item.id] = item
    return sorted(items.values(), key=lambda item: item.id), unmatched


def _check_keeper(path: Path, size_bytes: int) -> None:
    """The copy that stays must still be there, as cataloged, before another is removed."""
    try:
        info = check_regular_file(path)
    except FileOperationError as exc:
        msg = f"its keeper is not available: {exc}"
        raise FileOperationError(msg) from exc
    if info.st_size != size_bytes:
        msg = f"its keeper {path} has changed since it was cataloged; run `imvera scan`"
        raise FileOperationError(msg)


def _audit(
    action: AuditAction,
    at: datetime,
    file_id: int | None,
    source: str,
    destination: str | None,
    sha256_before: str,
    sha256_after: str | None,
    detail: str | None,
) -> AuditLogEntry:
    return AuditLogEntry(
        at=at,
        action=action,
        file_id=file_id,
        source=source,
        destination=destination,
        sha256_before=sha256_before,
        sha256_after=sha256_after,
        detail=detail,
    )
