"""Tag tables. Tags attach to image content (`images`), so they follow files that move.
`image_taggings` records which pictures a vision model has tagged."""

from datetime import datetime

from sqlalchemy import CheckConstraint, ForeignKey, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from imvera.catalog.schema import Image
from imvera.storage import Base

MANUAL_SOURCE = "manual"
"""`image_tags.source` for tags a person applied. Automated taggers never touch these rows."""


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
    """A vision model tagged this picture (`imvera tag ai`). Recorded even when the model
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
