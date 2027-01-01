"""`imvera trash` (list, purge) and `imvera restore`."""

import os
from pathlib import Path
from typing import Annotated, Any

import typer

from imvera.cli.common import (
    DryRunOption,
    FormatOption,
    OutputFormat,
    echo_list,
    emit_json,
    format_bytes,
    get_state,
    plural,
    write_mode,
)
from imvera.errors import ImveraError
from imvera.storage import AccessMode
from imvera.trash import (
    FileOperationError,
    Trash,
    TrashItem,
    find_items,
    list_items,
    purge_checks,
)

app = typer.Typer(help="Inspect and purge the trash.", no_args_is_help=True)


@app.command("list")
def list_trash(
    ctx: typer.Context,
    include_closed: Annotated[
        bool, typer.Option("--all", help="Also show restored and purged files.")
    ] = False,
    output_format: FormatOption = OutputFormat.TEXT,
) -> None:
    """Show the files in the trash."""
    state = get_state(ctx)
    with state.open_database(AccessMode.READ) as db, db.session() as session:
        items = list_items(session, include_closed=include_closed)

    if output_format is OutputFormat.JSON:
        emit_json([_item_json(item) for item in items])
        return
    if not items:
        typer.echo("The trash is empty.")
        return
    total = sum(item.size_bytes for item in items)
    typer.echo(f"{plural(len(items), 'file')}, {format_bytes(total)}:")
    for item in items:
        state_note = (
            f"purge after {item.purge_after:%Y-%m-%d %H:%M} UTC"
            if item.closed_at is None
            else f"{item.status.value} {item.closed_at:%Y-%m-%d %H:%M} UTC"
        )
        typer.echo(f"  #{item.id:<6} {item.original_path}")
        typer.echo(f"          {format_bytes(item.size_bytes)}, {state_note}; {item.reason}")


@app.command("purge")
def purge(
    ctx: typer.Context,
    dry_run: DryRunOption = False,
    output_format: FormatOption = OutputFormat.TEXT,
) -> None:
    """Delete trashed files for good once `trash.retention` has passed.

    A file is only deleted while another copy of its picture is present in the catalog;
    otherwise it stays in the trash. Meant to run from cron or a systemd timer. Exits
    with 1 if any file could not be deleted.
    """
    state = get_state(ctx)
    trash = Trash(state.settings.trash, chunk_size=state.settings.hashing.chunk_size)
    purged: list[TrashItem] = []
    kept: list[tuple[TrashItem, str]] = []
    failures: list[tuple[TrashItem, str]] = []
    with state.open_database(write_mode(dry_run)) as db, db.session() as session:
        with session.begin():
            checks = purge_checks(session)
        for check in checks:
            if check.blocked is not None:
                kept.append((check.item, check.blocked))
            elif dry_run:
                purged.append(check.item)
            else:
                try:
                    trash.purge(session, check.item)
                except FileOperationError as exc:
                    failures.append((check.item, str(exc)))
                else:
                    purged.append(check.item)

    if output_format is OutputFormat.JSON:
        emit_json(
            {
                "dry_run": dry_run,
                "purged": [_item_json(item) for item in purged],
                "purged_bytes": sum(item.size_bytes for item in purged),
                "kept": [{**_item_json(item), "reason": why} for item, why in kept],
                "failed": [{**_item_json(item), "message": why} for item, why in failures],
            }
        )
    else:
        size = format_bytes(sum(item.size_bytes for item in purged))
        verb = "Would delete" if dry_run else "Deleted"
        typer.echo(f"{verb} {plural(len(purged), 'file')} ({size}) for good.")
        echo_list("Deleted:" if not dry_run else "Would delete:", [i.original_path for i in purged])
        echo_list(f"Kept ({len(kept)}):", [f"{i.original_path}: {why}" for i, why in kept])
        echo_list(
            f"Failed ({len(failures)}):", [f"{i.original_path}: {why}" for i, why in failures]
        )
    if failures:
        raise typer.Exit(1)


def restore(
    ctx: typer.Context,
    paths: Annotated[
        list[Path] | None,
        typer.Argument(
            help="Original paths of trashed files (or their paths in the trash).",
            show_default=False,
        ),
    ] = None,
    ids: Annotated[
        list[int] | None,
        typer.Option("--id", help="Trash ids, as shown by `imvera trash list`."),
    ] = None,
    restore_all: Annotated[
        bool, typer.Option("--all", help="Restore everything in the trash.")
    ] = False,
    dry_run: DryRunOption = False,
    output_format: FormatOption = OutputFormat.TEXT,
) -> None:
    """Move files from the trash back to where they were.

    The SHA-256 is checked before and after the move, and nothing is overwritten: a file
    whose original path is taken again stays in the trash. Exits with 1 if any file could
    not be restored or was not found in the trash.
    """
    if not (paths or ids or restore_all):
        msg = "Pass paths, --id or --all."
        raise ImveraError(msg)
    state = get_state(ctx)
    trash = Trash(state.settings.trash, chunk_size=state.settings.hashing.chunk_size)
    restored: list[TrashItem] = []
    failures: list[tuple[str, str]] = []
    with state.open_database(write_mode(dry_run)) as db, db.session() as session:
        with session.begin():
            unmatched: list[str] = []
            if restore_all:
                items = list_items(session)
            else:
                items, unmatched = find_items(session, paths or [], ids or [])
        failures.extend((query, "not in the trash") for query in unmatched)
        for item in items:
            if dry_run:
                if os.path.lexists(item.original_path):
                    failures.append((item.original_path, "a file already exists there"))
                else:
                    restored.append(item)
                continue
            try:
                trash.restore(session, item)
            except FileOperationError as exc:
                failures.append((item.original_path, str(exc)))
            else:
                restored.append(item)

    if output_format is OutputFormat.JSON:
        emit_json(
            {
                "dry_run": dry_run,
                "restored": [_item_json(item) for item in restored],
                "failed": [{"path": path, "message": why} for path, why in failures],
            }
        )
    else:
        verb = "Would restore" if dry_run else "Restored"
        typer.echo(f"{verb} {plural(len(restored), 'file')}.")
        echo_list(verb + ":", [item.original_path for item in restored])
        echo_list(f"Failed ({len(failures)}):", [f"{path}: {why}" for path, why in failures])
    if failures:
        raise typer.Exit(1)


def _item_json(item: TrashItem) -> dict[str, Any]:
    return {
        "id": item.id,
        "original_path": item.original_path,
        "trash_path": item.trash_path,
        "sha256": item.sha256,
        "size_bytes": item.size_bytes,
        "reason": item.reason,
        "status": item.status.value,
        "trashed_at": item.trashed_at.isoformat(),
        "purge_after": item.purge_after.isoformat(),
        "closed_at": item.closed_at.isoformat() if item.closed_at else None,
    }
