"""`imvera config`: inspect the effective configuration."""

import typer

from imvera.cli.common import get_state
from imvera.config import CONFIG_ENV_VAR, settings_to_yaml, user_config_file
from imvera.resources import default_config_file

app = typer.Typer(help="Inspect the configuration.", no_args_is_help=True)


@app.command("show")
def show(ctx: typer.Context) -> None:
    """Print the effective configuration (defaults merged with the user file) as YAML."""
    typer.echo(settings_to_yaml(get_state(ctx).settings), nl=False)


@app.command("path")
def path(ctx: typer.Context) -> None:
    """Show which configuration files are in use."""
    state = get_state(ctx)
    typer.echo(f"Defaults:  {default_config_file()}")
    typer.echo(f"User file: {state.config_file or 'none'}")
    if state.config_file is None:
        typer.echo(f"  (looked for --config, ${CONFIG_ENV_VAR}, then {user_config_file()})")
