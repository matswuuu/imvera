"""Trash and audit tables."""

from datetime import datetime
from enum import StrEnum

from sqlalchemy import BigInteger, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column

from imvera.catalog.schema import File, Image
from imvera.storage import Base, string_enum


class TrashStatus(StrEnum):
    TRASHED = "trashed"
    """In the trash; `imvera restore` can bring it back."""
    RESTORED = "restored"
    PURGED = "purged"
    """Deleted for good after the retention period."""


class TrashItem(Base):
    """One file moved to the trash. Rows are kept after a restore or purge, as history."""

    __tablename__ = "trash_items"

    id: Mapped[int] = mapped_column(primary_key=True)
    file_id: Mapped[int] = mapped_column(ForeignKey(File.id), index=True)
    image_id: Mapped[int] = mapped_column(
        ForeignKey(Image.id), comment="The file's content when trashed"
    )
    original_path: Mapped[str] = mapped_column(comment="Where `imvera restore` puts it back")
    trash_path: Mapped[str] = mapped_column(unique=True)
    sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    keeper_image_id: Mapped[int] = mapped_column(
        ForeignKey(Image.id),
        comment="Content that must still be present elsewhere before this copy is purged",
    )
    reason: Mapped[str]
    status: Mapped[TrashStatus] = mapped_column(
        string_enum(TrashStatus, "trash_status"), index=True
    )
    trashed_at: Mapped[datetime]
    purge_after: Mapped[datetime] = mapped_column(index=True)
    closed_at: Mapped[datetime | None] = mapped_column(comment="When restored or purged")


class AuditAction(StrEnum):
    TRASH = "trash"
    RESTORE = "restore"
    PURGE = "purge"


class AuditLogEntry(Base):
    """Every file imvera moves, restores or deletes, with the SHA-256 checked before and
    after."""

    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(primary_key=True)
    at: Mapped[datetime] = mapped_column(index=True)
    action: Mapped[AuditAction] = mapped_column(string_enum(AuditAction, "audit_action"))
    file_id: Mapped[int | None] = mapped_column(ForeignKey(File.id), index=True)
    source: Mapped[str]
    destination: Mapped[str | None] = mapped_column(comment="NULL when the file was deleted")
    sha256_before: Mapped[str] = mapped_column(String(64))
    sha256_after: Mapped[str | None] = mapped_column(
        String(64), comment="NULL when the file was deleted"
    )
    detail: Mapped[str | None]
