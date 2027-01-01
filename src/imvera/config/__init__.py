"""Configuration: YAML files validated by Pydantic. Defaults live in `config/default.yaml`.

This package only depends on Pydantic and PyYAML so every other package can import it.
"""

from imvera.config.loader import (
    CONFIG_ENV_VAR,
    ConfigError,
    deep_merge,
    find_config_file,
    load_settings,
    settings_to_yaml,
    user_config_file,
)
from imvera.config.settings import (
    AI_KEEPER_CRITERIA,
    AiDuplicateSettings,
    AutoRemoveMethod,
    CatalogSettings,
    DeduplicationSettings,
    HashingSettings,
    KeeperCriterion,
    KeeperSettings,
    LoggingSettings,
    MetadataSettings,
    NearDuplicateSettings,
    PerceptualHashSettings,
    ScannerSettings,
    Settings,
    TaggingSettings,
    TrashSettings,
    WatchDeduplicationSettings,
    WatchSettings,
)

__all__ = [
    "AI_KEEPER_CRITERIA",
    "CONFIG_ENV_VAR",
    "AiDuplicateSettings",
    "AutoRemoveMethod",
    "CatalogSettings",
    "ConfigError",
    "DeduplicationSettings",
    "HashingSettings",
    "KeeperCriterion",
    "KeeperSettings",
    "LoggingSettings",
    "MetadataSettings",
    "NearDuplicateSettings",
    "PerceptualHashSettings",
    "ScannerSettings",
    "Settings",
    "TaggingSettings",
    "TrashSettings",
    "WatchDeduplicationSettings",
    "WatchSettings",
    "deep_merge",
    "find_config_file",
    "load_settings",
    "settings_to_yaml",
    "user_config_file",
]
