"""Find, read, merge and validate configuration files."""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from imvera.config.settings import Settings
from imvera.errors import ImveraError
from imvera.resources import default_config_file

CONFIG_ENV_VAR = "IMVERA_CONFIG"


class ConfigError(ImveraError):
    pass


def user_config_file() -> Path:
    """The per-user config location: $XDG_CONFIG_HOME/imvera/config.yaml."""
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "imvera" / "config.yaml"


def find_config_file(explicit: Path | None = None) -> Path | None:
    """Pick the user config: `explicit`, then $IMVERA_CONFIG, then the per-user file if present.

    An explicitly named file (argument or environment variable) must exist.
    """
    if explicit is not None:
        return _require_file(explicit, "--config")
    if env_value := os.environ.get(CONFIG_ENV_VAR):
        return _require_file(Path(env_value), f"${CONFIG_ENV_VAR}")
    candidate = user_config_file()
    return candidate if candidate.is_file() else None


def load_settings(
    config_file: Path | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> Settings:
    """Load defaults, merge `config_file` and then `overrides` on top, and validate the result."""
    data = _read_yaml(default_config_file())
    base_dir = Path.cwd()
    if config_file is not None:
        data = deep_merge(data, _read_yaml(config_file))
        base_dir = config_file.resolve().parent
    if overrides:
        data = deep_merge(data, overrides)
    try:
        return Settings.model_validate(data, context={"base_dir": base_dir})
    except ValidationError as exc:
        source = config_file if config_file is not None else "defaults"
        msg = f"Invalid configuration ({source}):\n{exc}"
        raise ConfigError(msg) from exc


def settings_to_yaml(settings: Settings) -> str:
    return yaml.safe_dump(settings.model_dump(mode="json"), sort_keys=False, allow_unicode=True)


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge mappings; values from `override` win, lists are replaced, not joined."""
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def _require_file(path: Path, origin: str) -> Path:
    path = path.expanduser()
    if not path.is_file():
        msg = f"Config file from {origin} not found: {path}"
        raise ConfigError(msg)
    return path


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as stream:
            loaded: object = yaml.safe_load(stream)
    except OSError as exc:
        msg = f"Cannot read config file {path}: {exc}"
        raise ConfigError(msg) from exc
    except yaml.YAMLError as exc:
        msg = f"Invalid YAML in {path}: {exc}"
        raise ConfigError(msg) from exc
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        msg = f"Config file {path} must contain a mapping at the top level"
        raise ConfigError(msg)
    return {str(key): value for key, value in loaded.items()}
