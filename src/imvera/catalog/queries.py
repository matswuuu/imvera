"""Read-side helpers over the catalog tables."""

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, selectinload

from imvera.catalog.schema import File, FileStatus, Image


@dataclass(frozen=True, slots=True)
class CatalogStats:
    files_present: int
    files_missing: int
    files_trashed: int
    images: int
    images_with_errors: int
    bytes_present: int


def catalog_stats(session: Session) -> CatalogStats:
    by_status = dict(session.execute(select(File.status, func.count()).group_by(File.status)).all())
    bytes_present = session.scalar(
        select(func.coalesce(func.sum(File.size_bytes), 0)).where(File.status == FileStatus.PRESENT)
    )
    images = session.scalar(select(func.count()).select_from(Image))
    with_errors = session.scalar(
        select(func.count())
        .select_from(Image)
        .where(or_(Image.pixel_error.is_not(None), Image.exif_error.is_not(None)))
    )
    return CatalogStats(
        files_present=by_status.get(FileStatus.PRESENT, 0),
        files_missing=by_status.get(FileStatus.MISSING, 0),
        files_trashed=by_status.get(FileStatus.TRASHED, 0),
        images=images or 0,
        images_with_errors=with_errors or 0,
        bytes_present=bytes_present or 0,
    )


def catalog_path_candidates(path: Path) -> list[str]:
    """How a user-supplied path may be spelled in the catalog: absolute as given, and with
    symlinks resolved. The file itself does not need to exist."""
    expanded = path.expanduser()
    candidates = [os.path.abspath(expanded), str(expanded.resolve())]  # noqa: PTH100
    return list(dict.fromkeys(candidates))


def present_files(session: Session, directories: Iterable[Path] | None = None) -> list[File]:
    """Present files, ordered by path: every one, or those under any of `directories`
    (user-supplied, spelled as `catalog_path_candidates` allows)."""
    stmt = select(File).where(File.status == FileStatus.PRESENT).order_by(File.path)
    if directories is not None:
        prefixes = {
            candidate.rstrip(os.sep) + os.sep
            for directory in directories
            for candidate in catalog_path_candidates(directory)
        }
        if not prefixes:
            return []
        stmt = stmt.where(or_(*(File.path.startswith(p, autoescape=True) for p in prefixes)))
    return list(session.scalars(stmt))


def find_files(session: Session, paths: Iterable[Path]) -> dict[Path, File | None]:
    """Catalog entry (with its image and sibling files loaded) for each user-supplied path."""
    wanted = {path: catalog_path_candidates(path) for path in paths}
    all_candidates = {candidate for candidates in wanted.values() for candidate in candidates}
    rows = {
        row.path: row
        for row in session.scalars(
            select(File)
            .where(File.path.in_(all_candidates))
            .options(selectinload(File.image).selectinload(Image.files))
        )
    }
    return {
        path: next((rows[c] for c in candidates if c in rows), None)
        for path, candidates in wanted.items()
    }
