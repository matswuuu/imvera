"""A vision model's assessment of single pictures (`imvera duplicates rank`), used to pick
the copy of a duplicate group that stays."""

from datetime import datetime

from sqlalchemy import CheckConstraint, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column

from imvera.catalog.schema import Image
from imvera.storage import Base


class ImageAssessment(Base):
    """What a vision model saw in one picture: a watermark, hidden parts, how good it is.

    Assessments attach to content (`images`), so they stay valid when files move. One row
    per image, model and assessor version; a new model or prompt asks again.
    """

    __tablename__ = "image_assessments"
    __table_args__ = (CheckConstraint("quality >= 1 AND quality <= 10", name="quality_range"),)

    image_id: Mapped[int] = mapped_column(
        ForeignKey(Image.id, ondelete="CASCADE"), primary_key=True
    )
    model: Mapped[str] = mapped_column(
        String(200), primary_key=True, comment="Model name as the API server knows it"
    )
    assessor_version: Mapped[str] = mapped_column(
        String(32), primary_key=True, comment="Version of the prompt and answer format"
    )
    watermark: Mapped[bool] = mapped_column(
        comment="A watermark, logo, signature or username is overlaid on the picture"
    )
    obscured: Mapped[bool] = mapped_column(
        comment="Part of the picture is hidden: spoiler blur, mosaic, bars, stickers"
    )
    quality: Mapped[int] = mapped_column(comment="Technical quality, 1 (poor) to 10 (excellent)")
    reason: Mapped[str | None] = mapped_column(comment="The model's explanation")
    assessed_at: Mapped[datetime]
