"""Notice file changes under the scan roots that could matter to the catalog.

Uses watchdog (inotify on Linux). It only tells the loop *that* something changed; the scan
that follows finds out what, so a missed or spurious event costs at most one run.
"""

import logging
import os
from collections.abc import Callable, Collection, Sequence
from pathlib import Path, PurePath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from watchdog.events import FileSystemEvent
    from watchdog.observers.api import BaseObserver

logger = logging.getLogger(__name__)

# Events that change what a scan finds. Opening or reading a file (which imvera's own scans
# do) and attribute changes don't.
_FILE_EVENTS = frozenset({"created", "deleted", "modified", "moved", "closed"})
_DIRECTORY_EVENTS = frozenset({"created", "deleted", "moved"})


def is_relevant(
    event_type: str,
    is_directory: bool,
    paths: Sequence[str],
    *,
    extensions: Collection[str],
    ignored: Sequence[str],
) -> bool:
    """Whether a file system event could change the catalog.

    `paths` are the event's source and (for moves) destination; `extensions` lower-case
    with a dot; `ignored` directories whose contents never count (imvera's trash).
    """
    if event_type == "events_lost":  # the kernel dropped events: anything may have changed
        return True
    paths = [path for path in paths if path and not _is_under(path, ignored)]
    if not paths:
        return False
    if is_directory:
        return event_type in _DIRECTORY_EVENTS
    return event_type in _FILE_EVENTS and any(
        PurePath(path).suffix.lower() in extensions for path in paths
    )


def _is_under(path: str, directories: Sequence[str]) -> bool:
    return any(path == d or path.startswith(d.rstrip(os.sep) + os.sep) for d in directories)


class ChangeWatcher:
    """Calls `on_change` (from watchdog's thread) for relevant events under the roots."""

    def __init__(
        self,
        roots: Sequence[Path],
        on_change: Callable[[], None],
        *,
        extensions: Collection[str],
        ignored: Sequence[Path],
        follow_symlinks: bool,
    ) -> None:
        self._roots = list(roots)
        self._on_change = on_change
        self._extensions = frozenset(extensions)
        # Both spellings, as the indexer does: events carry the watched (resolved) path.
        self._ignored = sorted({str(p) for d in ignored for p in (d, d.resolve())})
        self._follow_symlinks = follow_symlinks
        self._observer: BaseObserver | None = None

    def start(self) -> bool:
        """Start watching. False (with a warning logged) if the system refused, e.g. too
        many directories for the inotify watch limit."""
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer

        watcher = self

        class _Handler(FileSystemEventHandler):
            def on_any_event(self, event: FileSystemEvent) -> None:
                watcher._handle(event)

        observer = Observer()
        handler = _Handler()
        try:
            for root in self._roots:
                observer.schedule(
                    handler, root, recursive=True, follow_symlink=self._follow_symlinks
                )
            observer.start()
        except OSError as exc:
            observer.stop()
            logger.warning(
                "Cannot watch the roots for changes (%s); relying on watch.interval. On Linux, "
                "raising fs.inotify.max_user_watches usually helps.",
                exc.strerror or exc,
            )
            return False
        self._observer = observer
        logger.info("Watching %s for changes", ", ".join(map(str, self._roots)))
        return True

    def stop(self) -> None:
        if self._observer is not None:
            self._observer.stop()
            self._observer.join(timeout=10)
            self._observer = None

    def _handle(self, event: FileSystemEvent) -> None:
        paths = [os.fsdecode(event.src_path), os.fsdecode(event.dest_path)]
        if is_relevant(
            event.event_type,
            event.is_directory,
            paths,
            extensions=self._extensions,
            ignored=self._ignored,
        ):
            logger.debug("Change: %s %s", event.event_type, " -> ".join(p for p in paths if p))
            self._on_change()
