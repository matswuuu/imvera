"""Catalog-level commands: `init`, `info`, `stats`."""

from pathlib import Path
from typing import Annotated, Any

import typer
from sqlalchemy import func, select

from imvera.catalog import File, FileStatus, catalog_stats, find_files
from imvera.cli.common import (
    DryRunOption,
    FormatOption,
    OutputFormat,
    emit_json,
    format_bytes,
    get_state,
)
from imvera.deduplication import DuplicateGroup
from imvera.storage import AccessMode, schema_status, upgrade_database
from imvera.tagging import AppliedTag, Tag, tags_for_images


def init(
    ctx: typer.Context,
    dry_run: DryRunOption = False,
    output_format: FormatOption = OutputFormat.TEXT,
) -> None:
    """Create the catalog database, or upgrade its schema to this version of imvera.

    Other commands do this automatically; `init` makes it explicit.
    """
    path = get_state(ctx).settings.catalog.database
    before = schema_status(path)
    if not dry_run and not before.up_to_date:
        upgrade_database(path)
    if before.up_to_date:
        action = "up to date"
    elif not before.exists:
        action = "would create" if dry_run else "created"
    else:
        action = "would upgrade" if dry_run else "upgraded"

    if output_format is OutputFormat.JSON:
        emit_json(
            {
                "dry_run": dry_run,
                "database": str(path),
                "action": action,
                "from_revision": before.current,
                "to_revision": before.head,
            }
        )
        return
    typer.echo(f"Catalog: {path}")
    typer.echo(f"Schema:  {before.current or 'none'} -> {before.head} ({action})")


def info(
    ctx: typer.Context,
    paths: Annotated[list[Path], typer.Argument(help="Image files to look up.")],
    output_format: FormatOption = OutputFormat.TEXT,
) -> None:
    """Show what the catalog knows about image files. Exits with 1 if any is not cataloged."""
    state = get_state(ctx)
    with state.open_database(AccessMode.READ) as db, db.session() as session:
        found = find_files(session, paths)
        tags = tags_for_images(session, {f.image_id for f in found.values() if f is not None})
        entries = [
            {"query": str(path), **(_file_json(file, tags.get(file.image_id, [])) if file else {})}
            for path, file in found.items()
        ]

    if output_format is OutputFormat.JSON:
        emit_json(entries)
    else:
        for entry in entries:
            _print_entry(entry)
    if any("path" not in entry for entry in entries):
        raise typer.Exit(1)


def stats(ctx: typer.Context, output_format: FormatOption = OutputFormat.TEXT) -> None:
    """Summarize the catalog."""
    state = get_state(ctx)
    with state.open_database(AccessMode.READ) as db, db.session() as session:
        summary = catalog_stats(session)
        groups = dict(
            session.execute(
                select(DuplicateGroup.kind, func.count()).group_by(DuplicateGroup.kind)
            ).all()
        )
        tag_count = session.scalar(select(func.count()).select_from(Tag)) or 0

    data = {
        "database": str(state.settings.catalog.database),
        "files_present": summary.files_present,
        "files_missing": summary.files_missing,
        "files_trashed": summary.files_trashed,
        "images": summary.images,
        "images_with_errors": summary.images_with_errors,
        "bytes_present": summary.bytes_present,
        "duplicate_groups": {kind.value: count for kind, count in groups.items()},
        "tags": tag_count,
    }
    if output_format is OutputFormat.JSON:
        emit_json(data)
        return
    typer.echo(f"Catalog:            {data['database']}")
    typer.echo(
        f"Files:              {summary.files_present} present "
        f"({format_bytes(summary.bytes_present)}), {summary.files_missing} missing, "
        f"{summary.files_trashed} in the trash"
    )
    typer.echo(f"Distinct images:    {summary.images} ({summary.images_with_errors} with errors)")
    typer.echo(
        "Duplicate groups:   "
        + (", ".join(f"{count} {kind}" for kind, count in sorted(groups.items())) or "none stored")
    )
    typer.echo(f"Tags:               {tag_count}")


def _file_json(file: File, tags: list[AppliedTag]) -> dict[str, Any]:
    image = file.image
    return {
        "path": file.path,
        "status": file.status.value,
        "size_bytes": file.size_bytes,
        "mtime_ns": file.mtime_ns,
        "first_seen_at": file.first_seen_at.isoformat(),
        "indexed_at": file.indexed_at.isoformat(),
        "missing_since": file.missing_since.isoformat() if file.missing_since else None,
        "image": {
            "id": image.id,
            "sha256": image.sha256,
            "format": image.format,
            "width": image.width,
            "height": image.height,
            "orientation": image.orientation,
            "phash": image.phash,
            "dhash": image.dhash,
            "phash_mirror": image.phash_mirror,
            "dhash_mirror": image.dhash_mirror,
            "perceptual_params": image.perceptual_params,
            "taken_at": image.taken_at,
            "camera_make": image.camera_make,
            "camera_model": image.camera_model,
            "lens_model": image.lens_model,
            "exif": image.exif,
            "exif_read_at": image.exif_read_at.isoformat() if image.exif_read_at else None,
            "pixel_error": image.pixel_error,
            "exif_error": image.exif_error,
        },
        "tags": [{"tag": str(t.tag), "source": t.source, "confidence": t.confidence} for t in tags],
        "other_copies": [
            {"path": other.path, "status": other.status.value}
            for other in sorted(image.files, key=lambda f: f.path)
            if other.id != file.id
        ],
    }


def _print_entry(entry: dict[str, Any]) -> None:
    if "path" not in entry:
        typer.echo(f"{entry['query']}: not in the catalog")
        return
    image = entry["image"]
    typer.echo(entry["path"])
    rows: list[tuple[str, str]] = [
        ("status", entry["status"]),
        ("size", f"{format_bytes(entry['size_bytes'])} ({entry['size_bytes']} bytes)"),
        ("sha256", image["sha256"]),
    ]
    if image["width"] is not None:
        orientation = f", orientation {image['orientation']}" if image["orientation"] else ""
        rows.append(("image", f"{image['format']} {image['width']}x{image['height']}{orientation}"))
    if image["phash"]:
        rows.append(("phash/dhash", f"{image['phash']} / {image['dhash']}"))
    if image["phash_mirror"]:
        rows.append(("mirrored", f"{image['phash_mirror']} / {image['dhash_mirror']}"))
    if image["taken_at"]:
        rows.append(("taken", image["taken_at"]))
    camera = " ".join(filter(None, [image["camera_make"], image["camera_model"]]))
    if camera or image["lens_model"]:
        rows.append(("camera", " / ".join(filter(None, [camera, image["lens_model"]]))))
    if entry["tags"]:
        rows.append(("tags", ", ".join(t["tag"] for t in entry["tags"])))
    rows.extend(
        (
            "copy",
            f"{copy['path']}"
            + ("" if copy["status"] == FileStatus.PRESENT else f" ({copy['status']})"),
        )
        for copy in entry["other_copies"]
    )
    if image["pixel_error"]:
        rows.append(("image error", image["pixel_error"]))
    if image["exif_error"]:
        rows.append(("exif error", image["exif_error"]))
    for label, value in rows:
        typer.echo(f"  {label + ':':<13}{value}")
