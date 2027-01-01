"""`imvera tag`: manual tags, and tags from a vision model (`imvera tag ai`). Tags belong to
image content, so every copy of a file shares them."""

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Protocol

import typer
from sqlalchemy.orm import Session

from imvera.catalog import File, FileStatus, find_files, present_files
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
from imvera.config import AiDuplicateSettings, Settings
from imvera.errors import ImveraError
from imvera.storage import AccessMode, Database
from imvera.tagging import (
    MANUAL_SOURCE,
    TagChange,
    TagName,
    add_manual_tags,
    remove_manual_tags,
    tags_for_images,
)
from imvera.tagging.ai_tagger import TAGGER_VERSION, OpenAIImageTagger
from imvera.tagging.ai_tagging import TaggingReport, TagTarget, run_tagging
from imvera.tagging.models import loaded

app = typer.Typer(
    help="Add, remove and list tags; tag pictures with a vision model.", no_args_is_help=True
)

PathsArgument = Annotated[list[Path], typer.Argument(help="Cataloged image files.")]
TagsOption = Annotated[
    list[str],
    typer.Option("--tag", "-t", help="Tag as namespace:name, e.g. 'character:Raiden Shogun'."),
]

_PAST_TENSE = {"add": "Added", "remove": "Removed"}


class TagOperation(Protocol):
    def __call__(
        self,
        session: Session,
        image_ids: Sequence[int],
        tags: Sequence[TagName],
        *,
        dry_run: bool = False,
    ) -> list[TagChange]: ...


@app.command("add")
def add(
    ctx: typer.Context,
    paths: PathsArgument,
    tags: TagsOption,
    dry_run: DryRunOption = False,
    output_format: FormatOption = OutputFormat.TEXT,
) -> None:
    """Add manual tags to images."""
    _change_tags(ctx, paths, tags, add_manual_tags, "add", dry_run, output_format)


@app.command("remove")
def remove(
    ctx: typer.Context,
    paths: PathsArgument,
    tags: TagsOption,
    dry_run: DryRunOption = False,
    output_format: FormatOption = OutputFormat.TEXT,
) -> None:
    """Remove manual tags from images. Tags added by models are not affected."""
    _change_tags(ctx, paths, tags, remove_manual_tags, "remove", dry_run, output_format)


@app.command("list")
def list_tags(
    ctx: typer.Context,
    paths: PathsArgument,
    output_format: FormatOption = OutputFormat.TEXT,
) -> None:
    """Show the tags of images."""
    state = get_state(ctx)
    with state.open_database(AccessMode.READ) as db, db.session() as session:
        files = _require_cataloged(session, paths)
        applied = tags_for_images(session, {file.image_id for file in files.values()})

    if output_format is OutputFormat.JSON:
        emit_json(
            [
                {
                    "path": file.path,
                    "image_id": file.image_id,
                    "tags": [
                        {
                            "tag": str(tag.tag),
                            "source": tag.source,
                            "source_version": tag.source_version,
                            "confidence": tag.confidence,
                        }
                        for tag in applied.get(file.image_id, [])
                    ],
                }
                for file in files.values()
            ]
        )
        return
    for file in files.values():
        typer.echo(file.path)
        entries = applied.get(file.image_id, [])
        if not entries:
            typer.echo("  (no tags)")
        for tag in entries:
            origin = "manual" if tag.is_manual else f"{tag.source} {tag.confidence:.2f}"
            typer.echo(f"  {tag.tag}  ({origin})")


@app.command("ai")
def ai(
    ctx: typer.Context,
    paths: Annotated[
        list[Path] | None,
        typer.Argument(
            help="Cataloged image files or directories (default: every present file).",
            show_default=False,
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit",
            ge=0,
            help="Tag at most this many new pictures (default: tagging.max_images; 0 = no limit).",
            show_default=False,
        ),
    ] = None,
    retag: Annotated[
        bool,
        typer.Option(
            "--retag",
            help="Also ask about pictures the model tagged before, replacing its tags (e.g. "
            "after changing tagging.namespaces or min_confidence).",
        ),
    ] = False,
    dry_run: DryRunOption = False,
    output_format: FormatOption = OutputFormat.TEXT,
) -> None:
    """Tag pictures with a vision model.

    The model (tagging.model, on the server in deduplication.ai: OpenAI's API or a local
    OpenAI-compatible server such as Ollama, LM Studio, llama.cpp or vLLM) tags each
    picture in the namespaces of tagging.namespaces, e.g. character:Raiden Shogun. The
    pictures are sent to that server. Tags at or above tagging.min_confidence are stored
    with the model as their source; manual tags are never changed. Each picture is asked
    about once per model, so later runs only send new pictures.

    --dry-run sends nothing. Exits with 1 if the run stopped early because the server
    could not be used.
    """
    state = get_state(ctx)
    report = run_ai_tagging(state, paths, limit=limit, retag=retag, dry_run=dry_run)
    base_url = state.settings.deduplication.ai.base_url
    if output_format is OutputFormat.JSON:
        emit_json(_tagging_json(report, base_url))
    else:
        _print_tagging(report, base_url)
    if report.stopped is not None:
        raise typer.Exit(1)


def tagging_model(settings: Settings) -> str:
    """The model `imvera tag ai` uses; "" if none is configured."""
    return settings.tagging.model or settings.deduplication.ai.model


def run_ai_tagging(
    state: AppState,
    paths: Sequence[Path] | None,
    *,
    limit: int | None = None,
    retag: bool = False,
    dry_run: bool,
) -> TaggingReport:
    """`imvera tag ai` without the output (also a step of `imvera watch`)."""
    settings = state.settings
    connection = _tagging_connection(settings)
    cap = settings.tagging.max_images if limit is None else limit
    with state.open_database(write_mode(dry_run)) as db:
        with db.session() as session, session.begin():
            targets = _tag_targets(session, paths)
        if dry_run:
            return _run_tagging(db, settings, connection, targets, None, cap, retag, True)
        config = {
            "connection": connection.model_dump(),
            "tagging": settings.tagging.model_dump(),
        }
        with loaded(OpenAIImageTagger(), config) as tagger:
            return _run_tagging(db, settings, connection, targets, tagger, cap, retag, False)


def _run_tagging(
    db: Database,
    settings: Settings,
    connection: AiDuplicateSettings,
    targets: list[TagTarget],
    tagger: OpenAIImageTagger | None,
    cap: int,
    retag: bool,
    dry_run: bool,
) -> TaggingReport:
    return run_tagging(
        db,
        connection,
        targets,
        tagger_version=TAGGER_VERSION,
        tagger=tagger,
        min_confidence=settings.tagging.min_confidence,
        max_tags=settings.tagging.max_tags,
        limit=cap,
        retag=retag,
        dry_run=dry_run,
    )


def _tagging_connection(settings: Settings) -> AiDuplicateSettings:
    """The deduplication.ai connection, with tagging.model if it names one."""
    model = tagging_model(settings)
    if not model:
        msg = (
            "No vision model configured: set tagging.model or deduplication.ai.model (and "
            "deduplication.ai.base_url) in the config file. See `imvera config show`."
        )
        raise ImveraError(msg)
    if model == MANUAL_SOURCE:
        msg = f"A model named {MANUAL_SOURCE!r} cannot tag: its tags would look like manual ones."
        raise ImveraError(msg)
    return settings.deduplication.ai.model_copy(update={"model": model})


def _tag_targets(session: Session, paths: Sequence[Path] | None) -> list[TagTarget]:
    """One present file per image: of every present file, or of the given files and the
    present files under the given directories."""
    if not paths:
        files = present_files(session)
    else:
        found = find_files(session, paths)
        files = []
        unknown: list[str] = []
        for path, file in found.items():
            if file is not None:
                if file.status is not FileStatus.PRESENT:
                    msg = f"{path} is {file.status.value} (run `imvera scan` if it is back)."
                    raise ImveraError(msg)
                files.append(file)
            elif path.is_dir():
                files.extend(present_files(session, [path]))
            else:
                unknown.append(str(path))
        if unknown:
            msg = "Not in the catalog (run `imvera scan` first): " + ", ".join(unknown)
            raise ImveraError(msg)
    targets: dict[int, TagTarget] = {}
    for file in files:
        targets.setdefault(file.image_id, TagTarget(file.image_id, file.path))
    return list(targets.values())


def _tagging_json(report: TaggingReport, base_url: str) -> dict[str, Any]:
    return {
        "dry_run": report.dry_run,
        "model": report.model,
        "base_url": base_url,
        "tagger_version": report.tagger_version,
        "min_confidence": report.min_confidence,
        "pictures": report.targets,
        "already_tagged": report.already_tagged,
        "pending": report.pending,
        "tagged": [
            {
                "image_id": item.target.image_id,
                "path": item.target.path,
                "tags": [{"tag": str(p.tag), "confidence": p.confidence} for p in item.tags],
                "dropped": item.dropped,
            }
            for item in report.tagged
        ],
        "failed": [
            {"image_id": item.target.image_id, "path": item.target.path, "message": item.message}
            for item in report.failed
        ],
        "stopped": report.stopped,
    }


def _print_tagging(report: TaggingReport, base_url: str) -> None:
    if report.dry_run:
        typer.echo("Dry run: nothing was sent to the model, and nothing was stored.")
    typer.echo(f"Model: {report.model} at {base_url}")
    typer.echo(f"Pictures: {report.targets} ({report.already_tagged} tagged before)")
    if report.dry_run:
        typer.echo(f"Would tag {plural(report.pending, 'picture')}.")
    else:
        tags = sum(len(item.tags) for item in report.tagged)
        typer.echo(
            f"Tagged {plural(len(report.tagged), 'picture')} with {plural(tags, 'tag')} "
            f"(confidence >= {report.min_confidence:g}), {len(report.failed)} failed"
        )
        if report.pending:
            typer.echo(
                f"{plural(report.pending, 'picture')} left for later runs (--limit or "
                "tagging.max_images)."
            )
    echo_list(
        "Tags:",
        [
            f"{item.target.path}: "
            + (", ".join(f"{p.tag} ({p.confidence:.2f})" for p in item.tags) or "(none)")
            for item in report.tagged
        ],
    )
    echo_list(
        f"Failed ({len(report.failed)}):",
        [f"{item.target.path}: {item.message}" for item in report.failed],
    )
    if report.stopped is not None:
        typer.echo(f"Stopped early: {report.stopped}", err=True)


def _change_tags(
    ctx: typer.Context,
    paths: Sequence[Path],
    raw_tags: Sequence[str],
    operation: TagOperation,
    verb: str,
    dry_run: bool,
    output_format: OutputFormat,
) -> None:
    tags = [TagName.parse(raw) for raw in raw_tags]
    state = get_state(ctx)
    with (
        state.open_database(write_mode(dry_run)) as db,
        db.session() as session,
        session.begin(),
    ):
        files = _require_cataloged(session, paths)
        image_paths: dict[int, str] = {}
        for file in files.values():
            image_paths.setdefault(file.image_id, file.path)
        changes = operation(session, list(image_paths), tags, dry_run=dry_run)

    if output_format is OutputFormat.JSON:
        emit_json(_changes_json(changes, image_paths, verb=verb, dry_run=dry_run))
        return
    prefix = f"Would {verb}" if dry_run else _PAST_TENSE[verb]
    images = len({change.image_id for change in changes})
    typer.echo(f"{prefix} {plural(len(changes), 'tag')} on {plural(images, 'image')}.")
    sign = "+" if verb == "add" else "-"
    for change in changes:
        typer.echo(f"  {sign} {change.tag}  {image_paths[change.image_id]}")


def _changes_json(
    changes: Sequence[TagChange], image_paths: dict[int, str], *, verb: str, dry_run: bool
) -> dict[str, Any]:
    return {
        "dry_run": dry_run,
        "operation": verb,
        "changes": [
            {"image_id": c.image_id, "path": image_paths[c.image_id], "tag": str(c.tag)}
            for c in changes
        ],
    }


def _require_cataloged(session: Session, paths: Sequence[Path]) -> dict[Path, File]:
    found = find_files(session, paths)
    unknown = [str(path) for path, file in found.items() if file is None]
    if unknown:
        msg = "Not in the catalog (run `imvera scan` first): " + ", ".join(unknown)
        raise ImveraError(msg)
    return {path: file for path, file in found.items() if file is not None}
