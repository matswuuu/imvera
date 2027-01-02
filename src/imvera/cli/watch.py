"""`imvera watch`: keep the catalog up to date. Scans, then tags and deduplicates, at start,
after files change and on an interval (`imvera.workers` decides when; this module wires in
the same steps as the commands of the same names)."""

import dataclasses
import logging
import signal
import threading
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import Annotated

import typer
from sqlalchemy.exc import OperationalError

from imvera.catalog import ChangeKind, ScanReport
from imvera.cli.common import AppState, DryRunOption, format_bytes, get_state, plural
from imvera.cli.duplicates import (
    ranks_with_ai,
    run_ai_duplicate_check,
    run_find,
    run_rank,
    run_remove,
)
from imvera.cli.scan import run_scan, scan_roots
from imvera.cli.tags import (
    run_ai_tagging_method,
    run_cosplay_tagging_method,
    run_web_tagging_method,
    tagging_model,
)
from imvera.config import AutoRemoveMethod, TaggingMethod
from imvera.errors import ImveraError
from imvera.workers import ChangeWatcher, Trigger, WatchLoop

logger = logging.getLogger(__name__)

# auto_remove methods whose keeper depends on the best-copy ranking (`duplicates rank`).
_RANKED_METHODS: frozenset[AutoRemoveMethod] = frozenset({"near", "mirrored", "ai"})
# Paths listed in a log line before "and N more".
_LOG_LIST_LIMIT = 5


def watch(
    ctx: typer.Context,
    paths: Annotated[
        list[Path] | None,
        typer.Argument(
            help="Directories to scan and watch. Default: scanner.roots from the config."
        ),
    ] = None,
    once: Annotated[
        bool,
        typer.Option("--once", help="Run every step once, then exit (for cron or a timer)."),
    ] = False,
    dry_run: DryRunOption = False,
) -> None:
    """Scan, tag and deduplicate automatically: at start, after files change, and every
    watch.interval.

    Each run scans the roots, then runs the steps switched on in the `watch` config
    section: `tag`, `duplicates find`, `duplicates ai-check`, `duplicates rank` and
    `duplicates remove`, with the same settings and safety checks as those commands.
    Removed files only ever go to the trash. A run after a file change stops after the
    scan if the scan found nothing new, changed or missing. The AI steps are skipped while
    no vision model is configured.

    Runs in the foreground and logs a summary of every step; stop it with Ctrl-C or
    SIGTERM, which lets the current step finish (a second one aborts it). Errors in a step
    are logged and retried on the next run. With --once, exits with 1 if a step failed.
    --dry-run changes nothing and sends nothing to a model.
    """
    state = get_state(ctx)
    settings = state.settings.watch
    roots = scan_roots(state, paths)

    def run(trigger: Trigger) -> None:
        pipeline.run(trigger)

    loop = WatchLoop(
        run,
        interval=settings.interval,
        debounce=settings.debounce,
    )
    pipeline = _Pipeline(state, paths, dry_run=dry_run, stopping=lambda: loop.stopping)

    watcher: ChangeWatcher | None = None
    if settings.on_change and not once:
        watcher = ChangeWatcher(
            roots,
            loop.notify_change,
            extensions=state.settings.scanner.extensions,
            ignored=[state.settings.trash.path],
            follow_symlinks=state.settings.scanner.follow_symlinks,
        )
        if not watcher.start():
            watcher = None
            if not settings.interval:
                msg = (
                    "Cannot watch the roots for changes, and watch.interval is 0: nothing "
                    "would run after the first pass."
                )
                raise ImveraError(msg)
    try:
        with _stop_on_signals(loop):
            loop.run(once=once)
    finally:
        if watcher is not None:
            watcher.stop()
    if once and pipeline.failed:
        raise typer.Exit(1)


@contextmanager
def _stop_on_signals(loop: WatchLoop) -> Generator[None]:
    """SIGINT and SIGTERM stop the loop after the current step; a second one aborts."""
    if threading.current_thread() is not threading.main_thread():  # pragma: no cover
        yield
        return

    def handle(signum: int, _frame: FrameType | None) -> None:
        if loop.stopping:
            raise KeyboardInterrupt
        logger.info(
            "%s: stopping after the current step (send it again to abort)",
            signal.Signals(signum).name,
        )
        loop.stop()

    previous = {sig: signal.signal(sig, handle) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


class _Stopped(Exception):  # noqa: N818 - control flow, not an error
    """The loop is stopping: skip the remaining steps of this run."""


class _Pipeline:
    """One run: scan, then the configured tagging and deduplication steps."""

    def __init__(
        self,
        state: AppState,
        paths: Sequence[Path] | None,
        *,
        dry_run: bool,
        stopping: Callable[[], bool],
    ) -> None:
        self._state = state
        self._paths = paths
        self._dry_run = dry_run
        self._stopping = stopping
        self.failed = False
        """Whether a step of the latest run failed or stopped early."""

        settings = state.settings
        watch = settings.watch
        steps = watch.deduplication
        has_model = bool(settings.deduplication.ai.model)
        # Only the local classifier works without a vision model; `web` needs one to read results.
        self._tag_methods: tuple[TaggingMethod, ...] = tuple(
            method
            for method in settings.tagging.order
            if watch.tagging and (method == "cosplay" or tagging_model(settings))
        )
        self._find = steps.find
        self._ai_check = steps.ai_check and has_model
        self._rank = steps.rank and has_model and ranks_with_ai(settings.deduplication)
        self._remove = steps.remove
        if watch.tagging and len(self._tag_methods) < len(settings.tagging.order):
            off = [m for m in settings.tagging.order if m not in self._tag_methods]
            logger.info("tag (%s): off, no vision model configured", ", ".join(off))
        if steps.ai_check and not has_model:
            logger.info("duplicates ai-check: off, no vision model configured")
        if steps.rank and not self._rank:
            logger.info(
                "duplicates rank: off, no vision model configured or "
                "deduplication.keeper.order uses no AI criteria"
            )

    def run(self, trigger: Trigger) -> None:
        self.failed = False
        try:
            self._run(trigger)
        except _Stopped:
            logger.info("Stopping; skipped the remaining steps")

    def _run(self, trigger: Trigger) -> None:
        scan = self._step("scan", lambda: run_scan(self._state, self._paths, dry_run=self._dry_run))
        if scan is None:
            logger.warning("Skipping the other steps until a scan succeeds")
            return
        self._log_scan(scan)
        if trigger is Trigger.CHANGE and not _changed(scan):
            logger.info("Nothing changed; skipping the other steps")
            return

        self._tag_pictures()
        find_ok = True
        if self._find:
            find_ok = self._find_duplicates()
        if self._ai_check:
            self._check_pairs()
        ranked = True
        if self._rank:
            ranked = self._rank_copies()
        if self._remove:
            self._remove_duplicates(find_ok=find_ok, ranked=ranked)

    def _step[T](self, name: str, action: Callable[[], T]) -> T | None:
        """Run one step; log an expected failure and return None instead of raising."""
        if self._stopping():
            raise _Stopped
        try:
            return action()
        except ImveraError as exc:
            logger.error("%s failed: %s", name, exc)
        except OperationalError as exc:
            if "database is locked" not in str(exc.orig):
                raise
            logger.warning(
                "%s: the catalog is busy (another imvera command is writing to it); "
                "trying again next run",
                name,
            )
        self.failed = True
        return None

    def _prefix(self, name: str) -> str:
        return f"{name} (dry run)" if self._dry_run else name

    def _log_scan(self, report: ScanReport) -> None:
        counts = [
            f"{report.count(ChangeKind.NEW)} new",
            f"{report.count(ChangeKind.MODIFIED)} modified",
            f"{len(report.missing)} missing",
        ]
        if report.reappeared:
            counts.append(f"{len(report.reappeared)} back")
        if not report.dry_run:
            counts.append(f"indexed {plural(report.indexed, 'file')}")
        logger.info("%s: %s", self._prefix("scan"), ", ".join(counts))
        self._log_paths("scan: failed", [f"{f.path}: {f.message}" for f in report.failures])
        self._log_paths(
            "scan: could not read", [f"{e.path}: {e.message}" for e in report.walk_errors]
        )

    def _tag_pictures(self) -> None:
        """`imvera tag`, each method as its own step: one that fails doesn't stop the next."""
        order = self._tag_methods
        for position, method in enumerate(order):
            if method == "web":
                self._tag_from_web(order[:position])
            else:
                self._tag_with_model(method, order[:position])

    def _tag_with_model(self, method: TaggingMethod, after: Sequence[TaggingMethod]) -> None:
        name = f"tag ({method})"
        run = run_cosplay_tagging_method if method == "cosplay" else run_ai_tagging_method
        report = self._step(
            name, lambda: run(self._state, None, after=after, dry_run=self._dry_run)
        )
        if report is None:
            return
        if report.dry_run:
            logger.info("%s: would tag %s", self._prefix(name), plural(report.pending, "picture"))
            return
        tags = sum(len(item.tags) for item in report.tagged)
        logger.info(
            "%s: tagged %s with %s, %d failed, %d left for later runs",
            name,
            plural(len(report.tagged), "picture"),
            plural(tags, "tag"),
            len(report.failed),
            report.pending,
        )
        self._log_paths(f"{name}: failed", [f"{i.target.path}: {i.message}" for i in report.failed])
        self._check_stopped(name, report.stopped)

    def _tag_from_web(self, after: Sequence[TaggingMethod]) -> None:
        report = self._step(
            "tag (web)",
            lambda: run_web_tagging_method(self._state, None, after=after, dry_run=self._dry_run),
        )
        if report is None:
            return
        if report.dry_run:
            logger.info(
                "%s: would upload %s to Google",
                self._prefix("tag (web)"),
                plural(report.searched, "picture"),
            )
            return
        logger.info(
            "tag (web): searched %s, tagged %d, %d failed, %d left for later runs; "
            "%d searches this month",
            plural(report.searched, "picture"),
            len(report.tagged),
            len(report.failed),
            report.pending_searches,
            report.searches_this_month,
        )
        self._log_paths(
            "tag (web): failed", [f"{i.target.path}: {i.message}" for i in report.failed]
        )
        for reason in report.stopped:
            self._check_stopped("tag (web)", reason)

    def _find_duplicates(self) -> bool:
        result = self._step("duplicates find", lambda: run_find(self._state, dry_run=self._dry_run))
        if result is None:
            return False
        report, _ = result
        near = plural(len(report.near), "near group") if report.near_enabled else "near off"
        logger.info(
            "%s: %s (%s), %s",
            self._prefix("duplicates find"),
            plural(len(report.exact), "exact group"),
            plural(report.redundant_copies, "redundant copy", "redundant copies"),
            near,
        )
        return True

    def _check_pairs(self) -> None:
        result = self._step(
            "duplicates ai-check",
            lambda: run_ai_duplicate_check(self._state, dry_run=self._dry_run),
        )
        if result is None:
            return
        report, _ = result
        name = self._prefix("duplicates ai-check")
        if report.dry_run:
            logger.info("%s: would ask about %s", name, plural(report.pending, "pair"))
            return
        logger.info(
            "%s: asked about %s, %d failed, %d left for later runs; %s",
            name,
            plural(len(report.checked) + len(report.failed), "pair"),
            len(report.failed),
            report.pending,
            plural(len(report.groups), "ai group"),
        )
        self._check_stopped("duplicates ai-check", report.stopped)

    def _rank_copies(self) -> bool:
        """Whether every picture in near and ai groups is assessed now."""
        result = self._step("duplicates rank", lambda: run_rank(self._state, dry_run=self._dry_run))
        if result is None:
            return False
        report = result.report
        name = self._prefix("duplicates rank")
        if report.dry_run:
            logger.info("%s: would assess %s", name, plural(report.pending, "picture"))
        else:
            logger.info(
                "%s: assessed %s, %d failed, %d left for later runs",
                name,
                plural(len(report.assessed), "picture"),
                len(report.failed),
                report.pending,
            )
            self._check_stopped("duplicates rank", report.stopped)
        return report.stopped is None and not report.failed and not report.pending

    def _remove_duplicates(self, *, find_ok: bool, ranked: bool) -> None:
        name = self._prefix("duplicates remove")
        if not find_ok:
            logger.warning("%s: skipped, the duplicate groups could not be updated", name)
            return
        state = self._state
        auto_remove = state.settings.deduplication.auto_remove
        if not ranked and _RANKED_METHODS.intersection(auto_remove):
            # Their keeper could change once every copy is assessed; exact duplicates and
            # approved files (whose keeper was fixed on approval) can go now.
            logger.info("%s: near and ai groups wait until every picture in them is assessed", name)
            state = _with_auto_remove(
                state, tuple(m for m in auto_remove if m not in _RANKED_METHODS)
            )
        result = self._step("duplicates remove", lambda: run_remove(state, dry_run=self._dry_run))
        if result is None:
            return
        verb = "would move" if self._dry_run else "moved"
        logger.info(
            "%s: %s %s (%s) to the trash, %d skipped, %d failed; %s awaiting approval",
            name,
            verb,
            plural(len(result.trashed), "file"),
            format_bytes(result.trashed_bytes),
            len(result.plan.skipped),
            len(result.failures),
            plural(len(result.plan.awaiting_approval), "group"),
        )
        for trashed in result.trashed:
            logger.debug(
                "%s: %s (keeps %s)", name, trashed.removal.path, trashed.removal.keeper_path
            )
        if result.failures:
            self.failed = True
            self._log_paths(
                "duplicates remove: failed", [f"{path}: {msg}" for path, msg in result.failures]
            )

    def _check_stopped(self, name: str, stopped: str | None) -> None:
        if stopped is not None:
            self.failed = True
            logger.warning("%s stopped early: %s", name, stopped)

    @staticmethod
    def _log_paths(title: str, lines: Sequence[str]) -> None:
        if not lines:
            return
        shown = "; ".join(lines[:_LOG_LIST_LIMIT])
        more = f"; and {len(lines) - _LOG_LIST_LIMIT} more" if len(lines) > _LOG_LIST_LIMIT else ""
        logger.warning("%s (%d): %s%s", title, len(lines), shown, more)


def _changed(report: ScanReport) -> bool:
    """Whether a scan found anything new, changed, re-hashed, missing or back. Files that
    only failed again (retried every scan) don't count."""
    return (
        any(planned.change is not ChangeKind.RETRY for planned in report.to_index)
        or bool(report.missing)
        or bool(report.reappeared)
    )


def _with_auto_remove(state: AppState, auto_remove: tuple[AutoRemoveMethod, ...]) -> AppState:
    deduplication = state.settings.deduplication.model_copy(update={"auto_remove": auto_remove})
    settings = state.settings.model_copy(update={"deduplication": deduplication})
    return dataclasses.replace(state, settings=settings)
