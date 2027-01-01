from pathlib import Path

import pytest

from imvera.config import (
    ConfigError,
    deep_merge,
    find_config_file,
    load_settings,
    settings_to_yaml,
    user_config_file,
)


def test_defaults_file_is_complete_and_valid() -> None:
    settings = load_settings()

    assert settings.catalog.database == Path.home() / ".local/share/imvera/catalog.db"
    assert ".jpg" in settings.scanner.extensions
    assert settings.metadata.read_exif is True
    assert settings.deduplication.near.enabled is True


def test_user_file_is_merged_over_defaults(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("catalog:\n  workers: 3\nscanner:\n  exclude: ['drafts']\n")

    settings = load_settings(config)

    assert settings.catalog.workers == 3
    assert settings.catalog.batch_size == 256  # untouched default
    assert settings.scanner.exclude == ("drafts",)  # lists are replaced, not merged


def test_relative_paths_are_relative_to_the_config_file(tmp_path: Path) -> None:
    config = tmp_path / "conf" / "config.yaml"
    config.parent.mkdir()
    config.write_text("catalog:\n  database: data/catalog.db\nscanner:\n  roots: [../photos]\n")

    settings = load_settings(config)

    assert settings.catalog.database == tmp_path / "conf" / "data" / "catalog.db"
    assert settings.scanner.roots == (tmp_path / "conf" / ".." / "photos",)


def test_paths_expand_home_and_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PHOTO_DIR", "/srv/photos")

    settings = load_settings(
        overrides={"scanner": {"roots": ["$PHOTO_DIR/2026"]}, "catalog": {"database": "~/c.db"}}
    )

    assert settings.scanner.roots == (Path("/srv/photos/2026"),)
    assert settings.catalog.database == Path.home() / "c.db"


def test_extensions_are_normalized() -> None:
    settings = load_settings(overrides={"scanner": {"extensions": ["JPG", ".Png", "jpg"]}})

    assert settings.scanner.extensions == (".jpg", ".png")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"catalog": {"unknown_key": 1}}, "unknown_key"),
        ({"catalog": {"workers": -1}}, "workers"),
        ({"catalog": {"batch_size": 50_000}}, "batch_size"),
        ({"deduplication": {"near": {"phash_max_distance": 65}}}, "phash_max_distance"),
        ({"hashing": {"perceptual": {"max_border_fraction": 0.5}}}, "max_border_fraction"),
        ({"hashing": {"perceptual": {"border_tolerance": 256}}}, "border_tolerance"),
        ({"logging": {"level": "LOUD"}}, "level"),
    ],
)
def test_invalid_settings_are_rejected(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_settings(overrides=overrides)


def test_invalid_yaml_is_a_config_error(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("catalog: [unclosed\n")

    with pytest.raises(ConfigError, match="Invalid YAML"):
        load_settings(config)


def test_find_config_file_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert find_config_file() is None

    user_file = user_config_file()
    user_file.parent.mkdir(parents=True)
    user_file.write_text("{}\n")
    assert find_config_file() == user_file

    env_file = tmp_path / "env.yaml"
    env_file.write_text("{}\n")
    monkeypatch.setenv("IMVERA_CONFIG", str(env_file))
    assert find_config_file() == env_file

    explicit = tmp_path / "explicit.yaml"
    explicit.write_text("{}\n")
    assert find_config_file(explicit) == explicit


def test_explicit_config_file_must_exist(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        find_config_file(tmp_path / "missing.yaml")


def test_deep_merge_does_not_mutate_inputs() -> None:
    base = {"a": {"b": 1, "c": 2}}
    merged = deep_merge(base, {"a": {"b": 10}})

    assert merged == {"a": {"b": 10, "c": 2}}
    assert base == {"a": {"b": 1, "c": 2}}


def test_settings_round_trip_through_yaml(tmp_path: Path) -> None:
    settings = load_settings()
    dumped = tmp_path / "dumped.yaml"
    dumped.write_text(settings_to_yaml(settings))

    assert load_settings(dumped) == settings
