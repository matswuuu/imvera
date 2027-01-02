"""`imvera tag`: tags from a vision model, a cosplay classifier and a reverse image search, in
the configured order or from one of them (`--method`), and manual tags (`tag add`, `tag
remove`). Tags belong to image content, so every copy of a file shares them."""

from collections.abc import Collection, Sequence
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Protocol

import typer
from sqlalchemy.orm import Session
from typer.core import TyperGroup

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
from imvera.config import AiDuplicateSettings, Settings, TaggingMethod
from imvera.errors import ImveraError
from imvera.storage import AccessMode, Database
from imvera.tagging import (
    MANUAL_SOURCE,
    AppliedTag,
    TagChange,
    TagName,
    add_manual_tags,
    filled_namespaces,
    outranked_tags,
    remove_manual_tags,
    tags_for_images,
)
from imvera.tagging.ai_tagger import TAGGER_VERSION, OpenAIImageTagger
from imvera.tagging.ai_tagging import (
    FailedImage,
    TaggedImage,
    TaggingReport,
    TagTarget,
    run_tagging,
)
from imvera.tagging.cosplay_tagger import COSPLAY_NAMESPACE, CosplayTagger
from imvera.tagging.models import loaded
from imvera.tagging.web_search import GoogleWebSearch
from imvera.tagging.web_tagger import WebClueTagger
from imvera.tagging.web_tagging import WebTaggingReport, run_web_tagging


class _TagGroup(TyperGroup):
    """`imvera tag ...` is short for `imvera tag run ...` unless it names a subcommand."""

    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        if not args or (args[0] not in self.commands and args[0] != "--help"):
            args = ["run", *args]
        return super().parse_args(ctx, args)


app = typer.Typer(
    cls=_TagGroup,
    help="Tag pictures with a vision model, a local cosplay classifier or a web search: "
    "`imvera tag [PATHS] [--method cosplay|web|ai]` (options: `imvera tag run --help`). "
    "The other commands add, remove and list tags by hand.",
    subcommand_metavar="[PATHS]... | COMMAND [ARGS]...",
)

PathsArgument = Annotated[list[Path], typer.Argument(help="Cataloged image files.")]
TagsOption = Annotated[
    list[str],
    typer.Option("--tag", "-t", help="Tag as namespace:name, e.g. 'character:Raiden Shogun'."),
]

# Decoding keeps a few threads busy; ONNX Runtime spreads each picture over the cores.
_COSPLAY_CONCURRENCY = 4
# JPEGs are decoded at a reduced scale, still well above the classifier's input.
_COSPLAY_IMAGE_SIZE = 1024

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
    show_all: Annotated[
        bool,
        typer.Option("--all", help="Also show tags overruled by a method earlier in the order."),
    ] = False,
    output_format: FormatOption = OutputFormat.TEXT,
) -> None:
    """Show the tags of images.

    In each namespace, the automatic tags are those of the first method in tagging.order
    that found any; --all shows the others too.
    """
    state = get_state(ctx)
    with state.open_database(AccessMode.READ) as db, db.session() as session:
        files = _require_cataloged(session, paths)
        applied = tags_for_images(session, {file.image_id for file in files.values()})
    if not show_all:
        applied = _without_outranked(applied, state.settings.tagging.order)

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


@app.command("run")
def run(
    ctx: typer.Context,
    paths: Annotated[
        list[Path] | None,
        typer.Argument(
            help="Cataloged image files or directories (default: every present file).",
            show_default=False,
        ),
    ] = None,
    method: Annotated[
        TaggingMethod | None,
        typer.Option(
            "--method",
            "-m",
            help="Use only this method, whatever tagging.order says: cosplay (local "
            "classifier), web (reverse image search, UPLOADS THE PICTURES TO GOOGLE) or ai "
            "(vision model). Default: every method in "
            "tagging.order.",
            show_default=False,
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit",
            ge=0,
            help="Send at most this many new pictures per method (default: tagging.max_images "
            "for ai, tagging.web.max_images for web, none for cosplay; 0 = no limit). "
            "tagging.web.monthly_limit applies either way.",
            show_default=False,
        ),
    ] = None,
    retag: Annotated[
        bool,
        typer.Option(
            "--retag",
            help="Also tag pictures the method tagged before, replacing its tags (e.g. after "
            "changing the model or tagging.namespaces). ai sends them again; web reads the "
            "stored search results again and searches nothing twice.",
        ),
    ] = False,
    dry_run: DryRunOption = False,
    output_format: FormatOption = OutputFormat.TEXT,
) -> None:
    """Tag pictures automatically. This is the default: `imvera tag [PATHS]` runs it.

    Runs the methods in tagging.order, the most trusted first. Each namespace is filled by
    the first method that finds something for it, and a later method skips pictures whose
    namespaces are all filled already. Manual tags are never changed.

    ai: a vision model (tagging.model, on the server in deduplication.ai) looks at each
    picture. The pictures are sent to that server.

    cosplay: a classifier on this machine (tagging.cosplay.model) names the character a
    cosplayer is dressed as. Nothing is sent anywhere.

    web: UPLOADS THE PICTURES TO GOOGLE for a reverse image search (Cloud Vision Web
    Detection; needs an API key in the environment variable named by
    tagging.web.api_key_env, and may cost money). The same model then turns the page titles
    and labels found into tags. Pictures with a manual character tag are skipped.

    Each picture is sent once per method. --dry-run sends nothing; it counts for each method
    the pictures not filled so far. Exits with 1 if a method stopped early because its
    server could not be used.
    """
    state = get_state(ctx)
    order = (method,) if method else state.settings.tagging.order
    base_url = state.settings.deduplication.ai.base_url
    as_json = output_format is OutputFormat.JSON
    results: list[dict[str, Any]] = []
    stopped = False
    for position, current in enumerate(order):
        after = order[:position]
        if current == "web":
            found = run_web_tagging_method(
                state, paths, limit=limit, retag=retag, after=after, dry_run=dry_run
            )
            stopped = stopped or bool(found.stopped)
            results.append({"method": current, **_web_json(found)})
            show = partial(_print_web, found)
        else:
            run_method = (
                run_cosplay_tagging_method if current == "cosplay" else run_ai_tagging_method
            )
            report = run_method(
                state, paths, limit=limit, retag=retag, after=after, dry_run=dry_run
            )
            server = base_url if current == "ai" else None
            stopped = stopped or report.stopped is not None
            results.append({"method": current, **_tagging_json(report, server)})
            show = partial(_print_tagging, report, server)
        if not as_json:
            typer.echo(f"== {current}")
            show()
    if as_json:
        emit_json(results)
    if stopped:
        raise typer.Exit(1)


def tagging_model(settings: Settings) -> str:
    """The model `imvera tag` uses; "" if none is configured."""
    return settings.tagging.model or settings.deduplication.ai.model


def run_ai_tagging_method(
    state: AppState,
    paths: Sequence[Path] | None,
    *,
    limit: int | None = None,
    retag: bool = False,
    after: Sequence[TaggingMethod] = (),
    dry_run: bool,
) -> TaggingReport:
    """The `ai` method of `imvera tag`, without the output (also a step of `imvera watch`).
    Skips pictures the methods in `after` left nothing to add to."""
    settings = state.settings
    connection = _tagging_connection(settings)
    cap = settings.tagging.max_images if limit is None else limit
    with state.open_database(write_mode(dry_run)) as db:
        with db.session() as session, session.begin():
            targets = _unfilled(
                session, _tag_targets(session, paths), after, settings.tagging.namespaces
            )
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
        targets,
        model=connection.model,
        tagger_version=TAGGER_VERSION,
        tagger=tagger,
        min_confidence=settings.tagging.min_confidence,
        max_tags=settings.tagging.max_tags,
        concurrency=connection.concurrency,
        max_image_size=connection.max_image_size,
        limit=cap,
        retag=retag,
        dry_run=dry_run,
    )


def run_cosplay_tagging_method(
    state: AppState,
    paths: Sequence[Path] | None,
    *,
    limit: int | None = None,
    retag: bool = False,
    after: Sequence[TaggingMethod] = (),
    dry_run: bool,
) -> TaggingReport:
    """The `cosplay` method of `imvera tag`, without the output (also a step of `imvera
    watch`). Skips pictures the methods in `after` gave a character. A dry run loads the
    model too: its revision decides which pictures are still to be tagged."""
    tagging = state.settings.tagging
    with (
        loaded(CosplayTagger(), tagging.cosplay.model_dump()) as tagger,
        state.open_database(write_mode(dry_run)) as db,
    ):
        with db.session() as session, session.begin():
            targets = _unfilled(session, _tag_targets(session, paths), after, [COSPLAY_NAMESPACE])
        return run_tagging(
            db,
            targets,
            model=tagger.name,
            tagger_version=tagger.tagger_version,
            tagger=tagger,
            min_confidence=tagging.cosplay.min_confidence,
            max_tags=1,
            concurrency=_COSPLAY_CONCURRENCY,
            max_image_size=_COSPLAY_IMAGE_SIZE,
            limit=limit or 0,
            retag=retag,
            dry_run=dry_run,
        )


def run_web_tagging_method(
    state: AppState,
    paths: Sequence[Path] | None,
    *,
    limit: int | None = None,
    retag: bool = False,
    after: Sequence[TaggingMethod] = (),
    dry_run: bool,
) -> WebTaggingReport:
    """The `web` method of `imvera tag`, without the output (also a step of `imvera watch`).
    Skips pictures the methods in `after` left nothing to add to."""
    tagging = state.settings.tagging
    tagger = WebClueTagger(_tagging_connection(state.settings), tagging)
    with state.open_database(write_mode(dry_run)) as db:
        with db.session() as session, session.begin():
            targets = _unfilled(session, _tag_targets(session, paths), after, tagger.namespaces)
        return run_web_tagging(
            db,
            targets,
            searcher=GoogleWebSearch(),
            tagger=tagger,
            settings=tagging,
            limit=tagging.web.max_images if limit is None else limit,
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


def _without_outranked(
    applied: dict[int, list[AppliedTag]], order: Sequence[TaggingMethod]
) -> dict[int, list[AppliedTag]]:
    shown: dict[int, list[AppliedTag]] = {}
    for image_id, tags in applied.items():
        outranked = outranked_tags(tags, order)
        shown[image_id] = [tag for tag in tags if tag not in outranked]
    return shown


def _unfilled(
    session: Session,
    targets: list[TagTarget],
    methods: Sequence[TaggingMethod],
    namespaces: Collection[str],
) -> list[TagTarget]:
    """The targets that `methods` have not tagged in every one of `namespaces`."""
    if not methods:
        return targets
    filled = filled_namespaces(session, methods)
    wanted = set(namespaces)
    return [target for target in targets if not wanted <= filled.get(target.image_id, set())]


def _tagged_json(tagged: Sequence[TaggedImage]) -> list[dict[str, Any]]:
    return [
        {
            "image_id": item.target.image_id,
            "path": item.target.path,
            "tags": [{"tag": str(p.tag), "confidence": p.confidence} for p in item.tags],
            "dropped": item.dropped,
        }
        for item in tagged
    ]


def _failed_json(failed: Sequence[FailedImage]) -> list[dict[str, Any]]:
    return [
        {"image_id": item.target.image_id, "path": item.target.path, "message": item.message}
        for item in failed
    ]


def _web_json(report: WebTaggingReport) -> dict[str, Any]:
    return {
        "dry_run": report.dry_run,
        "source": report.source,
        "model": report.model,
        "pictures": report.targets,
        "manually_tagged": report.manually_tagged,
        "already_tagged": report.already_tagged,
        "searched": report.searched,
        "pending_searches": report.pending_searches,
        "pending_tagging": report.pending_tagging,
        "searches_this_month": report.searches_this_month,
        "monthly_limit": report.monthly_limit,
        "tagged": _tagged_json(report.tagged),
        "failed": _failed_json(report.failed),
        "stopped": report.stopped,
    }


def _tagging_json(report: TaggingReport, base_url: str | None) -> dict[str, Any]:
    return {
        "dry_run": report.dry_run,
        "model": report.model,
        "base_url": base_url,
        "tagger_version": report.tagger_version,
        "min_confidence": report.min_confidence,
        "pictures": report.targets,
        "already_tagged": report.already_tagged,
        "pending": report.pending,
        "tagged": _tagged_json(report.tagged),
        "failed": _failed_json(report.failed),
        "stopped": report.stopped,
    }


def _print_tagging(report: TaggingReport, base_url: str | None) -> None:
    """`base_url` is the model's server; None for a model on this machine."""
    if report.dry_run:
        typer.echo("Dry run: nothing was sent to the model, and nothing was stored.")
    typer.echo(f"Model: {report.model} {f'at {base_url}' if base_url else '(local)'}")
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
                f"{plural(report.pending, 'picture')} left for later runs "
                f"({'--limit or tagging.max_images' if base_url else '--limit'})."
            )
    _echo_results(report.tagged, report.failed)
    if report.stopped is not None:
        typer.echo(f"Stopped early: {report.stopped}", err=True)


def _print_web(report: WebTaggingReport) -> None:
    if report.dry_run:
        typer.echo("Dry run: nothing was sent to Google or the model, and nothing was stored.")
    typer.echo(
        f"Pictures: {report.targets} ({report.already_tagged} tagged from the web before, "
        f"{report.manually_tagged} skipped: manual character tag)"
    )
    cap = f" of {report.monthly_limit}" if report.monthly_limit else ""
    if report.dry_run:
        typer.echo(
            f"Would upload {plural(report.searched, 'picture')} to Google and read "
            f"{plural(report.pending_tagging, 'stored result')}."
        )
    else:
        tags = sum(len(item.tags) for item in report.tagged)
        typer.echo(
            f"Searched {plural(report.searched, 'picture')}; tagged "
            f"{plural(len(report.tagged), 'picture')} with {plural(tags, 'tag')}, "
            f"{len(report.failed)} failed"
        )
        if report.pending_tagging:
            typer.echo(
                f"{plural(report.pending_tagging, 'search result')} not read yet; the next run "
                "does, without searching again."
            )
    typer.echo(f"Searches this month: {report.searches_this_month}{cap}")
    if report.pending_searches:
        typer.echo(
            f"{plural(report.pending_searches, 'picture')} left for later runs (--limit, "
            "tagging.web.max_images or tagging.web.monthly_limit)."
        )
    _echo_results(report.tagged, report.failed)
    for reason in report.stopped:
        typer.echo(f"Stopped early: {reason}", err=True)


def _echo_results(tagged: Sequence[TaggedImage], failed: Sequence[FailedImage]) -> None:
    echo_list(
        "Tags:",
        [
            f"{item.target.path}: "
            + (", ".join(f"{p.tag} ({p.confidence:.2f})" for p in item.tags) or "(none)")
            for item in tagged
        ],
    )
    echo_list(
        f"Failed ({len(failed)}):", [f"{item.target.path}: {item.message}" for item in failed]
    )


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
