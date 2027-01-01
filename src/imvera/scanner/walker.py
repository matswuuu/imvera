"""Recursive discovery of image files."""

import logging
import os
import stat
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

from imvera.config import ScannerSettings

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FoundFile:
    path: str
    """Absolute path. Kept as `str` because scans can hold millions of these."""
    size: int
    mtime_ns: int
    device: int
    inode: int
    """With `device`, identifies the physical file: hardlinks (and followed symlinks) share it."""


@dataclass(frozen=True, slots=True)
class WalkError:
    path: str
    """Printable: bytes that are not valid UTF-8 are replaced."""
    message: str


type ErrorHandler = Callable[[WalkError], None]


class FileFilter:
    """Decides which directory entries a scan visits, per `ScannerSettings`."""

    def __init__(self, settings: ScannerSettings) -> None:
        self._extensions = frozenset(settings.extensions)
        self._exclude = settings.exclude
        self._include_hidden = settings.include_hidden

    def skips(self, name: str, relative_path: str) -> bool:
        """True if an entry (file or directory) is hidden or matches an exclude pattern."""
        if not self._include_hidden and name.startswith("."):
            return True
        return any(
            fnmatchcase(name, pattern) or fnmatchcase(relative_path, pattern)
            for pattern in self._exclude
        )

    def is_image_name(self, name: str) -> bool:
        return os.path.splitext(name)[1].lower() in self._extensions  # noqa: PTH122 - hot path


def walk(
    root: Path,
    settings: ScannerSettings,
    on_error: ErrorHandler | None = None,
    *,
    skip_dirs: Collection[str] = (),
) -> Iterator[FoundFile]:
    """Yield every image file under `root` (recursively), in a stable, sorted order.

    `root` must be absolute; it may also be a single file. Unreadable directories and files,
    and paths that are not valid UTF-8, are reported through `on_error` and skipped, and so
    are the directories in `skip_dirs` (absolute paths spelled as the walk reaches them).
    """
    skip = frozenset(skip_dirs)
    if not root.is_absolute():
        msg = f"scan root must be absolute: {root}"
        raise ValueError(msg)
    report = on_error or _log_error
    file_filter = FileFilter(settings)
    follow = settings.follow_symlinks

    try:
        root_stat = root.stat() if follow else root.lstat()
    except OSError as exc:
        report(_error(str(root), exc))
        return

    if stat.S_ISREG(root_stat.st_mode):
        if file_filter.is_image_name(root.name):
            found = _found_file(str(root), root_stat, report)
            if found is not None:
                yield found
        return
    if not stat.S_ISDIR(root_stat.st_mode):
        report(WalkError(_printable(str(root)), "not a directory or regular file"))
        return

    visited: set[tuple[int, int]] = {(root_stat.st_dev, root_stat.st_ino)}
    # Pre-order depth-first walk with an explicit stack. A directory's children are pushed
    # in reverse name order, so files and subdirectories come out in path order.
    stack: list[tuple[str, str] | FoundFile] = [(str(root), "")]
    while stack:
        item = stack.pop()
        if isinstance(item, FoundFile):
            yield item
            continue
        directory, relative_dir = item
        try:
            with os.scandir(directory) as iterator:
                entries = sorted(iterator, key=lambda entry: entry.name)
        except OSError as exc:
            report(_error(directory, exc))
            continue

        children: list[tuple[str, str] | FoundFile] = []
        for entry in entries:
            relative = f"{relative_dir}/{entry.name}" if relative_dir else entry.name
            if file_filter.skips(entry.name, relative):
                continue
            try:
                if entry.is_symlink() and not follow:
                    continue
                entry_stat = entry.stat(follow_symlinks=follow)
            except OSError as exc:
                report(_error(entry.path, exc))
                continue

            if stat.S_ISDIR(entry_stat.st_mode):
                key = (entry_stat.st_dev, entry_stat.st_ino)
                if entry.path in skip:
                    continue
                if key not in visited:  # guards against symlink loops
                    visited.add(key)
                    children.append((entry.path, relative))
            elif stat.S_ISREG(entry_stat.st_mode) and file_filter.is_image_name(entry.name):
                found = _found_file(entry.path, entry_stat, report)
                if found is not None:
                    children.append(found)
        stack.extend(reversed(children))


def _found_file(path: str, file_stat: os.stat_result, report: ErrorHandler) -> FoundFile | None:
    if _printable(path) != path:
        report(WalkError(_printable(path), "path is not valid UTF-8"))
        return None
    return FoundFile(
        path=path,
        size=file_stat.st_size,
        mtime_ns=file_stat.st_mtime_ns,
        device=file_stat.st_dev,
        inode=file_stat.st_ino,
    )


def _error(path: str, exc: OSError) -> WalkError:
    return WalkError(_printable(path), exc.strerror or str(exc))


def _printable(path: str) -> str:
    """`path` with undecodable bytes (surrogate escapes from os.fsdecode) replaced."""
    return path.encode("utf-8", "surrogateescape").decode("utf-8", "replace")


def _log_error(error: WalkError) -> None:
    logger.warning("Skipping %s: %s", error.path, error.message)
