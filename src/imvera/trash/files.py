"""Moving and deleting files with SHA-256 checks. Never overwrites an existing file."""

import contextlib
import errno
import logging
import os
import shutil
import stat
import uuid
from dataclasses import dataclass
from pathlib import Path

from imvera.errors import ImveraError
from imvera.hashing import sha256_file

logger = logging.getLogger(__name__)

# Filesystems without hardlinks (FAT, some network mounts) fail `os.link` with these.
_NO_HARDLINKS = frozenset(
    {errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EMLINK, errno.ENOSYS}
)


class FileOperationError(ImveraError):
    """A file could not be moved or deleted safely; it was left where it was."""


@dataclass(frozen=True, slots=True)
class MoveResult:
    sha256_before: str
    sha256_after: str
    copied: bool
    """True when the move crossed filesystems (copied, verified, then the source removed)."""


def check_regular_file(path: Path) -> os.stat_result:
    """`lstat` of `path`, which must be a regular file (not a symlink)."""
    try:
        info = path.lstat()
    except FileNotFoundError as exc:
        msg = f"{path} no longer exists"
        raise FileOperationError(msg) from exc
    except OSError as exc:
        msg = f"cannot read {path}: {exc.strerror or exc}"
        raise FileOperationError(msg) from exc
    if stat.S_ISLNK(info.st_mode):
        msg = f"{path} is a symlink; only regular files are moved"
        raise FileOperationError(msg)
    if not stat.S_ISREG(info.st_mode):
        msg = f"{path} is not a regular file"
        raise FileOperationError(msg)
    return info


def verify_sha256(path: Path, expected: str, chunk_size: int) -> str:
    try:
        actual = sha256_file(path, chunk_size)
    except OSError as exc:
        msg = f"cannot read {path}: {exc.strerror or exc}"
        raise FileOperationError(msg) from exc
    if actual != expected:
        msg = f"{path} has changed since it was cataloged (SHA-256 differs); run `imvera scan`"
        raise FileOperationError(msg)
    return actual


def move_verified(
    source: Path, destination: Path, expected_sha256: str, chunk_size: int
) -> MoveResult:
    """Move `source` to `destination`, keeping its timestamps.

    The source must hash to `expected_sha256` before the move and the destination after
    it. `destination` must not exist; its parent directories are created. Within one
    filesystem the file is linked (or renamed) into place; across filesystems it is copied
    next to the destination, synced and verified first, and the source is removed last.
    On failure the source is left in place and nothing is left at the destination.
    """
    check_regular_file(source)
    before = verify_sha256(source, expected_sha256, chunk_size)
    _require_free(destination)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        msg = f"cannot create {destination.parent}: {exc.strerror or exc}"
        raise FileOperationError(msg) from exc

    try:
        _place(source, destination)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            msg = f"cannot move {source} to {destination}: {exc.strerror or exc}"
            raise FileOperationError(msg) from exc
        after = _copy_across_filesystems(source, destination, expected_sha256, chunk_size)
        return MoveResult(before, after, copied=True)

    try:
        after = verify_sha256(destination, expected_sha256, chunk_size)
    except FileOperationError:
        _undo_move(destination, source)
        raise
    return MoveResult(before, after, copied=False)


def delete_verified(path: Path, expected_sha256: str, chunk_size: int) -> str:
    """Delete `path` for good after checking it still hashes to `expected_sha256`."""
    check_regular_file(path)
    digest = verify_sha256(path, expected_sha256, chunk_size)
    try:
        path.unlink()
    except OSError as exc:
        msg = f"cannot delete {path}: {exc.strerror or exc}"
        raise FileOperationError(msg) from exc
    return digest


def remove_empty_dir(path: Path) -> None:
    with contextlib.suppress(OSError):  # not empty, or already gone: nothing to do
        path.rmdir()


def _require_free(path: Path) -> None:
    if os.path.lexists(path):
        msg = f"{path} already exists; not overwriting it"
        raise FileOperationError(msg)


def _place(source: Path, destination: Path) -> None:
    """Give `source` the name `destination` within one filesystem, without overwriting."""
    try:
        os.link(source, destination, follow_symlinks=False)
    except OSError as exc:
        if exc.errno not in _NO_HARDLINKS:
            raise
        # No hardlinks here: rename, after checking again that nothing took the name.
        _require_free(destination)
        source.rename(destination)
        return
    source.unlink()


def _copy_across_filesystems(
    source: Path, destination: Path, expected_sha256: str, chunk_size: int
) -> str:
    partial = destination.with_name(f".{destination.name}.{uuid.uuid4().hex[:8]}.imvera-partial")
    try:
        shutil.copy2(source, partial, follow_symlinks=False)
        with partial.open("rb") as stream:
            os.fsync(stream.fileno())
        after = verify_sha256(partial, expected_sha256, chunk_size)
        _place(partial, destination)
    except BaseException as exc:
        partial.unlink(missing_ok=True)
        if isinstance(exc, FileOperationError):
            raise
        if isinstance(exc, OSError):
            msg = f"cannot copy {source} to {destination}: {exc.strerror or exc}"
            raise FileOperationError(msg) from exc
        raise
    try:
        source.unlink()
    except OSError as exc:
        destination.unlink(missing_ok=True)
        msg = f"cannot remove {source} after copying it: {exc.strerror or exc}"
        raise FileOperationError(msg) from exc
    return after


def _undo_move(moved: Path, original: Path) -> None:
    try:
        _place(moved, original)
    except OSError:
        logger.exception("Could not move %s back to %s; move it back by hand", moved, original)
