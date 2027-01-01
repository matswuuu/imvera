"""Stored duplicate groups, rebuilt by `imvera duplicates find` (exact and near) and
`imvera duplicates ai-check` (ai), removal approvals, and the vision model's verdicts."""

from datetime import datetime
from enum import StrEnum

from sqlalchemy import CheckConstraint, ForeignKey, String, false
from sqlalchemy.orm import Mapped, mapped_column, relationship

from imvera.catalog.schema import File, Image
from imvera.storage import Base, string_enum


class DuplicateKind(StrEnum):
    EXACT = "exact"
    """Byte-identical files (same SHA-256)."""
    NEAR = "near"
    """Different bytes, visually near-identical (perceptual hashes within thresholds),
    possibly mirrored."""
    AI = "ai"
    """A vision model judged them to be the same photo (`imvera duplicates ai-check`)."""


class AiVerdict(StrEnum):
    SAME = "same"
    """The same photograph, possibly resized, re-encoded, cropped, mirrored or edited."""
    SIMILAR = "similar"
    """The same scene or session, but another shot (pose, expression, angle, moment)."""
    DIFFERENT = "different"


class DuplicateGroup(Base):
    __tablename__ = "duplicate_groups"

    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[DuplicateKind] = mapped_column(
        string_enum(DuplicateKind, "duplicate_kind"), index=True
    )
    created_at: Mapped[datetime]

    members: Mapped[list[DuplicateGroupMember]] = relationship(
        back_populates="group", cascade="all, delete-orphan", passive_deletes=True
    )


class DuplicateGroupMember(Base):
    __tablename__ = "duplicate_group_members"

    group_id: Mapped[int] = mapped_column(
        ForeignKey("duplicate_groups.id", ondelete="CASCADE"), primary_key=True
    )
    file_id: Mapped[int] = mapped_column(
        ForeignKey(File.id, ondelete="CASCADE"), primary_key=True, index=True
    )
    image_id: Mapped[int] = mapped_column(
        ForeignKey(Image.id, ondelete="CASCADE"),
        comment="The file's content when grouped; members whose file changed since are stale",
    )
    is_keeper: Mapped[bool] = mapped_column(
        default=False, comment="Suggested copy to keep; only ever set in exact groups"
    )
    phash_distance: Mapped[int | None] = mapped_column(comment="To the group's anchor image")
    dhash_distance: Mapped[int | None] = mapped_column(comment="To the group's anchor image")
    mirrored: Mapped[bool] = mapped_column(
        default=False,
        server_default=false(),
        comment="The distances are to the anchor's mirror image: a flipped copy",
    )

    group: Mapped[DuplicateGroup] = relationship(back_populates="members")


class RemovalApproval(Base):
    """A person approved moving one file to the trash because `keeper_file_id` holds the
    same picture (`imvera duplicates approve`).

    Approvals outlive `imvera duplicates find` (which rebuilds the groups) and are used up
    when `imvera duplicates remove` trashes the file. They only hold while both files keep
    the content they had when approved.
    """

    __tablename__ = "duplicate_approvals"

    file_id: Mapped[int] = mapped_column(
        ForeignKey(File.id, ondelete="CASCADE"), primary_key=True, comment="File to remove"
    )
    image_id: Mapped[int] = mapped_column(
        ForeignKey(Image.id, ondelete="CASCADE"), comment="The file's content when approved"
    )
    keeper_file_id: Mapped[int] = mapped_column(
        ForeignKey(File.id, ondelete="CASCADE"), index=True, comment="File that stays"
    )
    keeper_image_id: Mapped[int] = mapped_column(
        ForeignKey(Image.id, ondelete="CASCADE"), comment="The keeper's content when approved"
    )
    kind: Mapped[DuplicateKind] = mapped_column(string_enum(DuplicateKind, "duplicate_kind"))
    approved_at: Mapped[datetime]


class AiDuplicateCheck(Base):
    """A vision model's verdict on whether two images are the same photo.

    Verdicts attach to content (`images`), so they stay valid when files move. One row per
    pair, model and judge version; a new model or prompt asks again.
    """

    __tablename__ = "ai_duplicate_checks"
    __table_args__ = (
        CheckConstraint("image_a_id < image_b_id", name="ordered_pair"),
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="confidence_range"),
    )

    image_a_id: Mapped[int] = mapped_column(
        ForeignKey(Image.id, ondelete="CASCADE"), primary_key=True
    )
    image_b_id: Mapped[int] = mapped_column(
        ForeignKey(Image.id, ondelete="CASCADE"), primary_key=True, index=True
    )
    model: Mapped[str] = mapped_column(
        String(200), primary_key=True, comment="Model name as the API server knows it"
    )
    judge_version: Mapped[str] = mapped_column(
        String(32), primary_key=True, comment="Version of the prompt and answer format"
    )
    verdict: Mapped[AiVerdict] = mapped_column(string_enum(AiVerdict, "ai_verdict"))
    confidence: Mapped[float]
    reason: Mapped[str | None] = mapped_column(comment="The model's explanation")
    checked_at: Mapped[datetime]
