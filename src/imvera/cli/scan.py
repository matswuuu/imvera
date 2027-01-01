"""`imvera scan`: index image files incrementally."""

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any

import typer
from sqlalchemy.orm import Session

from imvera.catalog import ChangeKind, ContentChange, Indexer, ScanReport, resolve_roots
from imvera.cli.common import (
    AppState,
    DryRunOption,
    FormatOption,
    OutputFormat,
    echo_list,
    emit_json,
    get_state,
    plural,
    write_mode,
)
from imvera.errors import ImveraError
from imvera.tagging import carry_over_manual_tags


def scan(
    ctx: typer.Context,
    paths: Annotated[
        list[Path] | None,
        typer.Argument(
            help="Directories or files to scan. Default: scanner.roots from the config."
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Also re-hash and re-analyze files that look unchanged."),
    ] = False,
    allow_empty_root: Annotated[
        bool,
        typer.Option(
            "--allow-empty-root",
            help="Accept a root with no images even though the catalog has files there "
            "(they are marked missing). Without it such a scan stops, since the usual cause "
            "is an unmounted drive.",
        ),
    ] = False,
    dry_run: DryRunOption = False,
    output_format: FormatOption = OutputFormat.TEXT,
) -> None:
    """Index new and changed image files; mark vanished ones missing.

    Unchanged files (same size and modification time) are skipped, so repeated scans are
    cheap; files whose earlier analysis failed are retried, and images hashed by an older
    version or with other `hashing.perceptual` settings are re-hashed. When a file's
    content changes, its manual tags are copied to the new content. Nothing on disk is
    modified.
    """
    report = run_scan(
        get_state(ctx), paths, force=force, allow_empty_root=allow_empty_root, dry_run=dry_run
    )
    if output_format is OutputFormat.JSON:
        emit_json(_to_json(report))
    else:
        _print_text(report)


def scan_roots(state: AppState, paths: Sequence[Path] | None) -> tuple[Path, ...]:
    """The given paths, or scanner.roots. A missing root is an error."""
    roots = resolve_roots(list(paths or state.settings.scanner.roots))
    if not roots:
        msg = "Nothing to scan: pass paths or set scanner.roots in the config."
        raise ImveraError(msg)
    return roots


def run_scan(
    state: AppState,
    paths: Sequence[Path] | None,
    *,
    force: bool = False,
    allow_empty_root: bool = False,
    dry_run: bool,
) -> ScanReport:
    """`imvera scan` without the output (also a step of `imvera watch`)."""
    roots = scan_roots(state, paths)
    indexer = Indexer(state.settings, on_content_changed=_carry_over_tags)
    with state.open_database(write_mode(dry_run, create=True)) as db, db.session() as session:
        plan = indexer.plan(session, roots, force=force, allow_empty_roots=allow_empty_root)
        if dry_run:
            return ScanReport.from_plan(plan, dry_run=True)
        return indexer.apply(session, plan)


def _carry_over_tags(session: Session, changes: Sequence[ContentChange]) -> None:
    carry_over_manual_tags(session, [(c.old_image_id, c.new_image_id) for c in changes])


def _to_json(report: ScanReport) -> dict[str, Any]:
    return {
        "dry_run": report.dry_run,
        "roots": report.roots,
        "counts": {
            "new": report.count(ChangeKind.NEW),
            "modified": report.count(ChangeKind.MODIFIED),
            "retry": report.count(ChangeKind.RETRY),
            "forced": report.count(ChangeKind.FORCED),
            "rehash": report.count(ChangeKind.REHASH),
            "unchanged": report.unchanged,
            "reappeared": len(report.reappeared),
            "missing": len(report.missing),
            "indexed": report.indexed,
            "known_content": report.known_content,
            "content_changed": len(report.content_changes),
            "failed": len(report.failures),
            "walk_errors": len(report.walk_errors),
        },
        "to_index": [{"path": p.path, "change": p.change.value} for p in report.to_index],
        "reappeared": report.reappeared,
        "missing": report.missing,
        "content_changes": [
            {"path": c.path, "old_image_id": c.old_image_id, "new_image_id": c.new_image_id}
            for c in report.content_changes
        ],
        "failures": [{"path": f.path, "message": f.message} for f in report.failures],
        "walk_errors": [{"path": e.path, "message": e.message} for e in report.walk_errors],
    }


def _print_text(report: ScanReport) -> None:
    if report.dry_run:
        typer.echo("Dry run: nothing was written.")
    typer.echo(f"Roots: {', '.join(report.roots)}")
    rows = [
        ("new", report.count(ChangeKind.NEW)),
        ("modified", report.count(ChangeKind.MODIFIED)),
        ("retry", report.count(ChangeKind.RETRY)),
        ("forced", report.count(ChangeKind.FORCED)),
        ("rehash", report.count(ChangeKind.REHASH)),
        ("unchanged", report.unchanged),
        ("reappeared", len(report.reappeared)),
        ("missing", len(report.missing)),
    ]
    for label, value in rows:
        if value or label in {"new", "modified", "unchanged", "missing"}:
            typer.echo(f"  {label:<11}{value:>8}")

    if report.dry_run:
        echo_list("Would index:", [f"{p.change.value:<9} {p.path}" for p in report.to_index])
        echo_list("Would mark missing:", report.missing)
        echo_list("Would mark present again:", report.reappeared)
    else:
        typer.echo(
            f"Indexed {plural(report.indexed, 'file')} "
            f"({report.known_content} with content already in the catalog)."
        )
        echo_list(
            "Content changed (manual tags copied to the new content):",
            [change.path for change in report.content_changes],
        )
        echo_list("Marked missing:", report.missing)
    echo_list(
        f"Failed ({len(report.failures)}):", [f"{f.path}: {f.message}" for f in report.failures]
    )
    echo_list(
        f"Could not read ({len(report.walk_errors)}):",
        [f"{e.path}: {e.message}" for e in report.walk_errors],
    )
