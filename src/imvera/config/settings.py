"""Pydantic models for the YAML configuration.

The models carry no defaults: every value comes from `config/default.yaml`, which the
loader deep-merges with the user's file. That keeps the YAML the single source of defaults.
"""

import os
import re
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    ValidationInfo,
    field_validator,
    model_validator,
)


def _expand_path(value: Path, info: ValidationInfo) -> Path:
    expanded = Path(os.path.expandvars(value.expanduser()))
    if not expanded.is_absolute():
        context = info.context if isinstance(info.context, dict) else {}
        base_dir = context.get("base_dir")
        expanded = (base_dir if isinstance(base_dir, Path) else Path.cwd()) / expanded
    return expanded


type ExpandedPath = Annotated[Path, AfterValidator(_expand_path)]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CatalogSettings(_Section):
    database: ExpandedPath
    workers: Annotated[int, Field(ge=0)]
    # Bounded so per-batch `IN (...)` lists stay under SQLite's variable limit.
    batch_size: Annotated[int, Field(ge=1, le=10000)]

    def worker_count(self) -> int:
        return self.workers or os.process_cpu_count() or 1


class ScannerSettings(_Section):
    roots: tuple[ExpandedPath, ...]
    extensions: tuple[str, ...]
    exclude: tuple[str, ...]
    include_hidden: bool
    follow_symlinks: bool

    @field_validator("extensions")
    @classmethod
    def _normalize_extensions(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        normalized: dict[str, None] = {}
        for raw in value:
            ext = raw.strip().lower()
            if not ext.strip("."):
                msg = f"invalid file extension: {raw!r}"
                raise ValueError(msg)
            normalized["." + ext.lstrip(".")] = None
        return tuple(normalized)


class PerceptualHashSettings(_Section):
    trim_borders: bool
    border_tolerance: Annotated[int, Field(ge=0, le=255)]
    # At most 45% per side, so at least a tenth of the picture is always hashed.
    max_border_fraction: Annotated[float, Field(gt=0, le=0.45)]


class HashingSettings(_Section):
    chunk_size: Annotated[int, Field(ge=4096)]
    perceptual: PerceptualHashSettings


class MetadataSettings(_Section):
    read_exif: bool
    exiftool: Annotated[str, Field(min_length=1)]


class NearDuplicateSettings(_Section):
    enabled: bool
    phash_max_distance: Annotated[int, Field(ge=0, le=64)]
    dhash_max_distance: Annotated[int, Field(ge=0, le=64)]
    match_mirrored: bool


type AutoRemoveMethod = Literal["exact", "near", "mirrored", "ai"]
"""How a duplicate was found, for `deduplication.auto_remove`: byte-identical (`exact`),
perceptual hashes (`near`), perceptual hashes of the mirror image (`mirrored`), or a
vision model's verdict (`ai`)."""


class AiDuplicateSettings(_Section):
    """`imvera duplicates ai-check`: a vision model behind an OpenAI-compatible API."""

    base_url: Annotated[str, Field(pattern=r"^https?://\S+$")]
    model: str
    api_key_env: Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
    response_format: Literal["json_schema", "json_object", "none"]
    temperature: Annotated[float | None, Field(ge=0, le=2)]
    image_detail: Literal["auto", "low", "high"]
    max_image_size: Annotated[int, Field(ge=64, le=4096)]
    jpeg_quality: Annotated[int, Field(ge=30, le=95)]
    timeout: Annotated[float, Field(gt=0)]
    max_retries: Annotated[int, Field(ge=0, le=10)]
    concurrency: Annotated[int, Field(ge=1, le=64)]
    candidate_phash_max_distance: Annotated[int, Field(ge=0, le=64)]
    candidate_dhash_max_distance: Annotated[int, Field(ge=0, le=64)]
    min_confidence: Annotated[float, Field(ge=0, le=1)]
    max_pairs: Annotated[int, Field(ge=0)]


type KeeperCriterion = Literal["no_watermark", "no_spoiler", "quality", "resolution", "file_size"]
"""What makes one copy of a near or ai duplicate group the better keeper, for
`deduplication.keeper.order`: no watermark, nothing hidden (spoiler blur, mosaic, bars,
stickers), the vision model's quality score, the most pixels, or the largest file. The
first three come from `imvera duplicates rank`."""

AI_KEEPER_CRITERIA: frozenset[KeeperCriterion] = frozenset(
    {"no_watermark", "no_spoiler", "quality"}
)
"""Criteria that need a vision model's assessment (`imvera duplicates rank`)."""


class KeeperSettings(_Section):
    """Which copy of a near or ai duplicate group stays."""

    order: tuple[KeeperCriterion, ...]
    quality_tolerance: Annotated[int, Field(ge=0, le=9)]
    max_images: Annotated[int, Field(ge=0)]

    @field_validator("order")
    @classmethod
    def _unique(cls, value: tuple[KeeperCriterion, ...]) -> tuple[KeeperCriterion, ...]:
        return tuple(dict.fromkeys(value))


class DeduplicationSettings(_Section):
    near: NearDuplicateSettings
    ai: AiDuplicateSettings
    keeper: KeeperSettings
    auto_remove: tuple[AutoRemoveMethod, ...]

    @field_validator("auto_remove")
    @classmethod
    def _check_auto_remove(
        cls, value: tuple[AutoRemoveMethod, ...]
    ) -> tuple[AutoRemoveMethod, ...]:
        if "mirrored" in value and "near" not in value:
            msg = "'mirrored' matches are near-duplicates: list 'near' too"
            raise ValueError(msg)
        return tuple(dict.fromkeys(value))


TAG_NAMESPACE_PATTERN = r"^[a-z0-9][a-z0-9_.-]{0,63}$"
"""What a tag namespace may look like (`imvera.tagging.TagName` enforces the same)."""


type TaggingMethod = Literal["cosplay", "web", "ai"]
"""How pictures are tagged automatically, for `tagging.order`: a local classifier of cosplay
characters (`cosplay`), a reverse image search (`web`) or a vision model (`ai`)."""


class CosplayTaggingSettings(_Section):
    """The `cosplay` method of `imvera tag`: a local classifier run with ONNX Runtime."""

    model: ExpandedPath | None
    min_confidence: Annotated[float, Field(ge=0, le=1)]


class WebTaggingSettings(_Section):
    """The `web` method of `imvera tag`: a reverse image search with Google Cloud Vision."""

    api_key_env: Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
    namespaces: tuple[str, ...]
    """Which of `tagging.namespaces` web results may fill."""
    monthly_limit: Annotated[int, Field(ge=0)]
    max_images: Annotated[int, Field(ge=0)]
    max_image_size: Annotated[int, Field(ge=64, le=4096)]
    timeout: Annotated[float, Field(gt=0)]


class TaggingSettings(_Section):
    """Automatic tagging (`imvera tag`). The model is on the server
    configured in `deduplication.ai`; only its name may differ."""

    order: Annotated[tuple[TaggingMethod, ...], Field(min_length=1)]
    """The methods `imvera tag` and `watch` run, the most trusted first."""
    model: str
    """Model name as the server knows it; "" uses `deduplication.ai.model`."""
    namespaces: dict[Annotated[str, Field(pattern=TAG_NAMESPACE_PATTERN)], str]
    """Namespace -> what belongs in it (the model reads the description). The YAML may map
    a namespace to null to drop one the defaults define; the validator removes those."""
    min_confidence: Annotated[float, Field(ge=0, le=1)]
    max_tags: Annotated[int, Field(ge=1, le=200)]
    max_images: Annotated[int, Field(ge=0)]
    cosplay: CosplayTaggingSettings
    web: WebTaggingSettings

    @field_validator("order")
    @classmethod
    def _unique(cls, value: tuple[TaggingMethod, ...]) -> tuple[TaggingMethod, ...]:
        return tuple(dict.fromkeys(value))

    @field_validator("namespaces", mode="before")
    @classmethod
    def _drop_nulls(cls, value: object) -> object:
        if isinstance(value, dict):
            return {key: text for key, text in value.items() if text is not None}  # pyright: ignore[reportUnknownVariableType]
        return value

    @field_validator("namespaces")
    @classmethod
    def _some_namespace(cls, value: dict[str, str]) -> dict[str, str]:
        if not value:
            msg = "needs at least one namespace"
            raise ValueError(msg)
        blank = [namespace for namespace, text in value.items() if not text.strip()]
        if blank:
            msg = f"describe what belongs in {', '.join(blank)}: the model reads it"
            raise ValueError(msg)
        return {namespace: " ".join(text.split()) for namespace, text in value.items()}


_DURATION_UNITS = {"w": 604800, "d": 86400, "h": 3600, "m": 60, "s": 1}
_DURATION_PATTERN = re.compile(r"(\d+)\s*([wdhms])")


def _parse_duration(value: object) -> object:
    """`30d`, `12h`, `2w`, `1d12h`, ... (units w, d, h, m, s). Other values pass through to
    pydantic's own timedelta parsing (seconds or ISO 8601, e.g. `P30D`)."""
    if not isinstance(value, str):
        return value
    text = value.strip().lower()
    if not text or _DURATION_PATTERN.sub("", text).strip():
        return value
    seconds = sum(
        int(count) * _DURATION_UNITS[unit] for count, unit in _DURATION_PATTERN.findall(text)
    )
    return timedelta(seconds=seconds)


def _format_duration(value: timedelta) -> str:
    seconds = int(value.total_seconds())
    for unit, size in _DURATION_UNITS.items():
        if seconds % size == 0 and (seconds or unit == "d"):
            return f"{seconds // size}{unit}"
    raise AssertionError  # pragma: no cover - "s" always divides


def _non_negative(value: timedelta) -> timedelta:
    if value < timedelta(0):
        msg = "must not be negative"
        raise ValueError(msg)
    return value


type Duration = Annotated[
    timedelta,
    BeforeValidator(_parse_duration),
    AfterValidator(_non_negative),
    PlainSerializer(_format_duration, return_type=str),
]


class TrashSettings(_Section):
    directory: ExpandedPath | None
    """None in the YAML means `trash` next to the catalog; `Settings` fills it in."""
    retention: Duration

    @property
    def path(self) -> Path:
        if self.directory is None:  # pragma: no cover - Settings always fills it in
            msg = "trash.directory was not resolved"
            raise AssertionError(msg)
        return self.directory


class WatchDeduplicationSettings(_Section):
    """Which `imvera duplicates` steps `imvera watch` runs."""

    find: bool
    ai_check: bool
    rank: bool
    remove: bool


class WatchSettings(_Section):
    """`imvera watch`: scan, tag and deduplicate when files change and on a schedule."""

    on_change: bool
    debounce: Duration
    interval: Duration
    """How often to run when no change was seen; 0 = only on changes."""
    tagging: bool
    deduplication: WatchDeduplicationSettings

    @model_validator(mode="after")
    def _runs_at_all(self) -> Self:
        if not self.on_change and not self.interval:
            msg = "set on_change: true or an interval, or `imvera watch` would never run again"
            raise ValueError(msg)
        return self


class LoggingSettings(_Section):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"]


class Settings(_Section):
    catalog: CatalogSettings
    scanner: ScannerSettings
    hashing: HashingSettings
    metadata: MetadataSettings
    deduplication: DeduplicationSettings
    tagging: TaggingSettings
    trash: TrashSettings
    watch: WatchSettings
    logging: LoggingSettings

    @field_validator("trash")
    @classmethod
    def _trash_next_to_catalog(cls, value: TrashSettings, info: ValidationInfo) -> TrashSettings:
        # Fields validate in order, so `catalog` is done. Keeping the trash beside the
        # catalog puts it on the same persistent storage (e.g. the /data volume in Docker).
        catalog = info.data.get("catalog")
        if value.directory is None and isinstance(catalog, CatalogSettings):
            return value.model_copy(update={"directory": catalog.database.parent / "trash"})
        return value
