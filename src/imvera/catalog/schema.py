"""Catalog tables.

`images` holds one row per distinct content (SHA-256); `files` holds one row per path.
Exact duplicates are several files pointing at the same image, and anything attached to an
image (tags, later embeddings) follows the content when files are moved or copied.
"""

from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import BigInteger, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from imvera.storage import Base, string_enum


class FileStatus(StrEnum):
    PRESENT = "present"
    MISSING = "missing"
    """Not found by the latest scan of its root: deleted, moved away, or no longer in scope
    (excluded, hidden, symlinked). The row and its history are kept."""
    TRASHED = "trashed"
    """Moved to the trash by imvera; `imvera restore` brings it back. Scans leave it alone
    unless a file shows up at the path again."""
    DELETED = "deleted"
    """Moved to the trash by imvera and deleted for good after the retention period."""


class Image(Base):
    __tablename__ = "images"

    id: Mapped[int] = mapped_column(primary_key=True)
    sha256: Mapped[str] = mapped_column(String(64), unique=True)
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    format: Mapped[str | None] = mapped_column(String(16))
    width: Mapped[int | None] = mapped_column(comment="Displayed width (EXIF orientation applied)")
    height: Mapped[int | None] = mapped_column(
        comment="Displayed height (EXIF orientation applied)"
    )
    orientation: Mapped[int | None]
    phash: Mapped[str | None] = mapped_column(String(16))
    dhash: Mapped[str | None] = mapped_column(String(16))
    phash_mirror: Mapped[str | None] = mapped_column(
        String(16), comment="pHash of the picture flipped left to right"
    )
    dhash_mirror: Mapped[str | None] = mapped_column(
        String(16), comment="dHash of the picture flipped left to right"
    )
    perceptual_params: Mapped[str | None] = mapped_column(
        String(64),
        comment="How the perceptual hashes were computed (version and settings); "
        "NULL for hashes from before it was recorded",
    )
    pixel_error: Mapped[str | None] = mapped_column(
        comment="Why the latest decode failed; earlier results, if any, are kept"
    )
    taken_at: Mapped[str | None] = mapped_column(String(40), comment="ISO 8601 capture time")
    camera_make: Mapped[str | None]
    camera_model: Mapped[str | None]
    lens_model: Mapped[str | None]
    exif: Mapped[dict[str, Any] | None]
    exif_read_at: Mapped[datetime | None] = mapped_column(
        comment="Last successful EXIF read; NULL if EXIF was never read"
    )
    exif_error: Mapped[str | None] = mapped_column(
        comment="Why the latest EXIF read failed; earlier results, if any, are kept"
    )
    analysis_failures: Mapped[int] = mapped_column(
        default=0,
        server_default="0",
        comment="Consecutive analysis runs that ended with an error; reset by a clean run",
    )
    analyzed_at: Mapped[datetime]
    created_at: Mapped[datetime]

    files: Mapped[list[File]] = relationship(back_populates="image")


class File(Base):
    __tablename__ = "files"

    id: Mapped[int] = mapped_column(primary_key=True)
    path: Mapped[str] = mapped_column(unique=True, comment="Absolute path")
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id"), index=True)
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    mtime_ns: Mapped[int] = mapped_column(BigInteger)
    device: Mapped[int] = mapped_column(BigInteger, comment="st_dev; with inode, finds hardlinks")
    inode: Mapped[int] = mapped_column(BigInteger, comment="st_ino; 0 if the filesystem has none")
    status: Mapped[FileStatus] = mapped_column(string_enum(FileStatus, "file_status"), index=True)
    first_seen_at: Mapped[datetime]
    indexed_at: Mapped[datetime]
    missing_since: Mapped[datetime | None]

    image: Mapped[Image] = relationship(back_populates="files")
