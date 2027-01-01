"""initial catalog schema

Revision ID: 79dcf9f08560
Revises:
Create Date: 2027-01-01 19:29:24.948906

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "79dcf9f08560"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "duplicate_groups",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column(
            "kind",
            sa.Enum(
                "exact",
                "near",
                name="duplicate_kind",
                native_enum=False,
                create_constraint=True,
                length=16,
            ),
            nullable=False,
        ),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_duplicate_groups")),
    )
    with op.batch_alter_table("duplicate_groups", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_duplicate_groups_kind"), ["kind"], unique=False)

    op.create_table(
        "images",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("format", sa.String(length=16), nullable=True),
        sa.Column(
            "width",
            sa.Integer(),
            nullable=True,
            comment="Displayed width (EXIF orientation applied)",
        ),
        sa.Column(
            "height",
            sa.Integer(),
            nullable=True,
            comment="Displayed height (EXIF orientation applied)",
        ),
        sa.Column("orientation", sa.Integer(), nullable=True),
        sa.Column("phash", sa.String(length=16), nullable=True),
        sa.Column("dhash", sa.String(length=16), nullable=True),
        sa.Column(
            "pixel_error",
            sa.String(),
            nullable=True,
            comment="Why the latest decode failed; earlier results, if any, are kept",
        ),
        sa.Column("taken_at", sa.String(length=40), nullable=True, comment="ISO 8601 capture time"),
        sa.Column("camera_make", sa.String(), nullable=True),
        sa.Column("camera_model", sa.String(), nullable=True),
        sa.Column("lens_model", sa.String(), nullable=True),
        sa.Column("exif", sa.JSON(), nullable=True),
        sa.Column(
            "exif_read_at",
            sa.DateTime(),
            nullable=True,
            comment="Last successful EXIF read; NULL if EXIF was never read",
        ),
        sa.Column(
            "exif_error",
            sa.String(),
            nullable=True,
            comment="Why the latest EXIF read failed; earlier results, if any, are kept",
        ),
        sa.Column(
            "analysis_failures",
            sa.Integer(),
            server_default="0",
            nullable=False,
            comment="Consecutive analysis runs that ended with an error; reset by a clean run",
        ),
        sa.Column("analyzed_at", sa.DateTime(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_images")),
        sa.UniqueConstraint("sha256", name=op.f("uq_images_sha256")),
    )
    op.create_table(
        "tags",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("namespace", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_tags")),
        sa.UniqueConstraint("namespace", "name", name=op.f("uq_tags_namespace_name")),
    )
    op.create_table(
        "files",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("path", sa.String(), nullable=False, comment="Absolute path"),
        sa.Column("image_id", sa.Integer(), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("mtime_ns", sa.BigInteger(), nullable=False),
        sa.Column(
            "device", sa.BigInteger(), nullable=False, comment="st_dev; with inode, finds hardlinks"
        ),
        sa.Column(
            "inode", sa.BigInteger(), nullable=False, comment="st_ino; 0 if the filesystem has none"
        ),
        sa.Column(
            "status",
            sa.Enum(
                "present",
                "missing",
                name="file_status",
                native_enum=False,
                create_constraint=True,
                length=16,
            ),
            nullable=False,
        ),
        sa.Column("first_seen_at", sa.DateTime(), nullable=False),
        sa.Column("indexed_at", sa.DateTime(), nullable=False),
        sa.Column("missing_since", sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(["image_id"], ["images.id"], name=op.f("fk_files_image_id_images")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_files")),
        sa.UniqueConstraint("path", name=op.f("uq_files_path")),
    )
    with op.batch_alter_table("files", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_files_image_id"), ["image_id"], unique=False)
        batch_op.create_index(batch_op.f("ix_files_status"), ["status"], unique=False)

    op.create_table(
        "image_tags",
        sa.Column("image_id", sa.Integer(), nullable=False),
        sa.Column("tag_id", sa.Integer(), nullable=False),
        sa.Column(
            "source",
            sa.String(length=64),
            nullable=False,
            comment="'manual' or the name of the model that produced it",
        ),
        sa.Column(
            "source_version",
            sa.String(length=64),
            nullable=True,
            comment="Model version; NULL for manual tags",
        ),
        sa.Column("confidence", sa.Double(), nullable=False, comment="1.0 for manual tags"),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.CheckConstraint(
            "confidence >= 0 AND confidence <= 1", name=op.f("ck_image_tags_confidence_range")
        ),
        sa.ForeignKeyConstraint(
            ["image_id"], ["images.id"], name=op.f("fk_image_tags_image_id_images")
        ),
        sa.ForeignKeyConstraint(["tag_id"], ["tags.id"], name=op.f("fk_image_tags_tag_id_tags")),
        sa.PrimaryKeyConstraint("image_id", "tag_id", "source", name=op.f("pk_image_tags")),
    )
    with op.batch_alter_table("image_tags", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_image_tags_tag_id"), ["tag_id"], unique=False)

    op.create_table(
        "duplicate_group_members",
        sa.Column("group_id", sa.Integer(), nullable=False),
        sa.Column("file_id", sa.Integer(), nullable=False),
        sa.Column(
            "image_id",
            sa.Integer(),
            nullable=False,
            comment="The file's content when grouped; members whose file changed since are stale",
        ),
        sa.Column(
            "is_keeper",
            sa.Boolean(),
            nullable=False,
            comment="Suggested copy to keep; only ever set in exact groups",
        ),
        sa.Column(
            "phash_distance", sa.Integer(), nullable=True, comment="To the group's anchor image"
        ),
        sa.Column(
            "dhash_distance", sa.Integer(), nullable=True, comment="To the group's anchor image"
        ),
        sa.ForeignKeyConstraint(
            ["file_id"],
            ["files.id"],
            name=op.f("fk_duplicate_group_members_file_id_files"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["group_id"],
            ["duplicate_groups.id"],
            name=op.f("fk_duplicate_group_members_group_id_duplicate_groups"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["image_id"],
            ["images.id"],
            name=op.f("fk_duplicate_group_members_image_id_images"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("group_id", "file_id", name=op.f("pk_duplicate_group_members")),
    )
    with op.batch_alter_table("duplicate_group_members", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_duplicate_group_members_file_id"), ["file_id"], unique=False
        )


def downgrade() -> None:
    with op.batch_alter_table("duplicate_group_members", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_duplicate_group_members_file_id"))

    op.drop_table("duplicate_group_members")
    with op.batch_alter_table("image_tags", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_image_tags_tag_id"))

    op.drop_table("image_tags")
    with op.batch_alter_table("files", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_files_status"))
        batch_op.drop_index(batch_op.f("ix_files_image_id"))

    op.drop_table("files")
    op.drop_table("tags")
    op.drop_table("images")
    with op.batch_alter_table("duplicate_groups", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_duplicate_groups_kind"))

    op.drop_table("duplicate_groups")
