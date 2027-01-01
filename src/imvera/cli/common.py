"""Shared CLI plumbing: app state, common options, output helpers."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer

from imvera.config import Settings
from imvera.storage import AccessMode, Database, open_database

# Lists in text output are cut off after this many entries; JSON output is always complete.
TEXT_LIST_LIMIT = 20


class OutputFormat(StrEnum):
    TEXT = "text"
    JSON = "json"


DryRunOption = Annotated[
    bool,
    typer.Option("--dry-run", help="Report what would change without writing anything."),
]
FormatOption = Annotated[
    OutputFormat,
    typer.Option("--format", "-f", help="Output format.", case_sensitive=False),
]


@dataclass(frozen=True, slots=True)
class AppState:
    settings: Settings
    config_file: Path | None

    def open_database(self, mode: AccessMode) -> Database:
        return open_database(self.settings.catalog.database, mode)


def get_state(ctx: typer.Context) -> AppState:
    state = ctx.find_root().obj
    if not isinstance(state, AppState):  # pragma: no cover - the root callback always sets it
        msg = "CLI state not initialized"
        raise TypeError(msg)
    return state


def write_mode(dry_run: bool, *, create: bool = False) -> AccessMode:
    """How a mutating command opens the catalog. Only `create` commands (scan) may create
    it; others fail on a missing catalog instead of leaving an empty one behind."""
    if dry_run:
        return AccessMode.PREVIEW
    return AccessMode.WRITE if create else AccessMode.MODIFY


def emit_json(payload: Any) -> None:
    typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))


def echo_list(title: str, lines: Sequence[str], *, limit: int = TEXT_LIST_LIMIT) -> None:
    if not lines:
        return
    typer.echo(title)
    for line in lines[:limit]:
        typer.echo(f"  {line}")
    if len(lines) > limit:
        typer.echo(f"  ... and {len(lines) - limit} more (use --format json for the full list)")


def plural(count: int, noun: str, plural_noun: str | None = None) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {plural_noun or noun + 's'}"


def format_bytes(count: int) -> str:
    size = float(count)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    raise AssertionError  # pragma: no cover - loop always returns
