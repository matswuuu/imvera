"""Tag tables. Tags attach to image content (`images`), so they follow files that move.
`image_taggings` records which pictures a model has tagged, `web_searches` the reverse
image searches sent and what they found."""

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, CheckConstraint, ForeignKey, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from imvera.catalog.schema import Image
from imvera.storage import Base

MANUAL_SOURCE = "manual"
"""`image_tags.source` for tags a person applied. Automated taggers never touch these rows."""
WEB_SOURCE = "google-web-detection"
"""`image_tags.source` for tags from a reverse image search."""
COSPLAY_SOURCE = "cosplay-characters"
"""`image_tags.source` for tags from the local cosplay classifier. Any other source is the
name of a vision model."""


class Tag(Base):
    __tablename__ = "tags"
    __table_args__ = (UniqueConstraint("namespace", "name"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    namespace: Mapped[str] = mapped_column(String(64))
    name: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime]


class ImageTag(Base):
    """One tag on one image from one source. The same tag may come from several sources
    (e.g. manual and a model), each in its own row."""

    __tablename__ = "image_tags"
    __table_args__ = (
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="confidence_range"),
    )

    image_id: Mapped[int] = mapped_column(ForeignKey(Image.id), primary_key=True)
    tag_id: Mapped[int] = mapped_column(ForeignKey(Tag.id), primary_key=True, index=True)
    source: Mapped[str] = mapped_column(
        String(64), primary_key=True, comment="'manual' or the name of the model that produced it"
    )
    source_version: Mapped[str | None] = mapped_column(
        String(64), comment="Model version; NULL for manual tags"
    )
    confidence: Mapped[float] = mapped_column(comment="1.0 for manual tags")
    created_at: Mapped[datetime]

    tag: Mapped[Tag] = relationship(lazy="joined")


class ImageTagging(Base):
    """A model tagged this picture (`imvera tag`). Recorded even when the model
    found nothing worth a tag, so the picture isn't sent again. The tags themselves are
    `image_tags` rows whose source is the model.

    One row per image, model and tagger version; a new model or prompt tags again.
    """

    __tablename__ = "image_taggings"

    image_id: Mapped[int] = mapped_column(
        ForeignKey(Image.id, ondelete="CASCADE"), primary_key=True
    )
    model: Mapped[str] = mapped_column(
        String(200), primary_key=True, comment="Model name as the API server knows it"
    )
    tagger_version: Mapped[str] = mapped_column(
        String(32), primary_key=True, comment="Version of the prompt and answer format"
    )
    tag_count: Mapped[int] = mapped_column(comment="Tags stored (at or above min_confidence)")
    tagged_at: Mapped[datetime]


class WebSearch(Base):
    """One reverse image search sent for a picture (`imvera tag`, method `web`). Searches
    cost money, so results are kept and read again instead of searching again, and every row
    counts towards the monthly limit, also a failed search."""

    __tablename__ = "web_searches"

    id: Mapped[int] = mapped_column(primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey(Image.id, ondelete="CASCADE"), index=True)
    engine: Mapped[str] = mapped_column(String(64), comment="Search service that was asked")
    searched_at: Mapped[datetime] = mapped_column(index=True)
    clues: Mapped[dict[str, Any] | None] = mapped_column(
        JSON(none_as_null=True), comment="What the search found; NULL when it failed"
    )
