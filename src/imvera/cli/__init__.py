"""Command-line interface. Commands are non-interactive, so they can run from cron or systemd."""

import logging
from pathlib import Path
from typing import Annotated, Any

import typer
from sqlalchemy.exc import OperationalError
from typer.core import TyperGroup

from imvera import __version__
from imvera.cli import catalog, config, duplicates, scan, tags, trash, watch
from imvera.cli.common import AppState
from imvera.config import find_config_file, load_settings
from imvera.errors import ImveraError
from imvera.log import configure_logging


class _Group(TyperGroup):
    """Print expected errors as one line on stderr (exit status 1) instead of a traceback."""

    def invoke(self, ctx: Any) -> Any:
        try:
            return super().invoke(ctx)
        except ImveraError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(1) from exc
        except OperationalError as exc:
            if "database is locked" not in str(exc.orig):
                raise
            typer.echo(
                "Error: the catalog is busy (another imvera command is writing to it). "
                "Try again later.",
                err=True,
            )
            raise typer.Exit(1) from exc


app = typer.Typer(
    name="imvera",
    cls=_Group,
    help="Catalog, deduplicate and tag large image collections. Everything runs locally, "
    "unless you point the AI commands (`duplicates ai-check`, `duplicates rank`, `tag ai`, "
    "and `watch`, which runs them) at a cloud API.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    add_completion=False,
)
app.command()(catalog.init)
app.command()(scan.scan)
app.command()(catalog.info)
app.command()(catalog.stats)
app.command()(trash.restore)
app.command()(watch.watch)
app.add_typer(duplicates.app, name="duplicates")
app.add_typer(trash.app, name="trash")
app.add_typer(tags.app, name="tag")
app.add_typer(config.app, name="config")


def _print_version(value: bool) -> None:
    if value:
        typer.echo(f"imvera {__version__}")
        raise typer.Exit


@app.callback()
def _root(
    ctx: typer.Context,
    config_file: Annotated[
        Path | None,
        typer.Option(
            "--config",
            "-c",
            help="Config file to merge over the defaults. Default: $IMVERA_CONFIG, then "
            "~/.config/imvera/config.yaml if it exists.",
            dir_okay=False,
        ),
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Log debug output.")] = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Log warnings only.")] = False,
    _version: Annotated[
        bool,
        typer.Option("--version", callback=_print_version, is_eager=True, help="Show the version."),
    ] = False,
) -> None:
    resolved = find_config_file(config_file)
    settings = load_settings(resolved)
    level = "DEBUG" if verbose else "WARNING" if quiet else settings.logging.level
    configure_logging(level)
    logging.getLogger(__name__).debug("Config file: %s", resolved or "none (defaults)")
    ctx.obj = AppState(settings=settings, config_file=resolved)


def main() -> None:
    app()
