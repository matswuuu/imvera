"""perceptual hash params and mirror hashes

Revision ID: 8ffdc65e9bb8
Revises: 79dcf9f08560
Create Date: 2027-01-01 19:41:40.204175

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "8ffdc65e9bb8"
down_revision: str | None = "79dcf9f08560"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("duplicate_group_members", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "mirrored",
                sa.Boolean(),
                server_default=sa.text("0"),
                nullable=False,
                comment="The distances are to the anchor's mirror image: a flipped copy",
            )
        )

    with op.batch_alter_table("images", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "phash_mirror",
                sa.String(length=16),
                nullable=True,
                comment="pHash of the picture flipped left to right",
            )
        )
        batch_op.add_column(
            sa.Column(
                "dhash_mirror",
                sa.String(length=16),
                nullable=True,
                comment="dHash of the picture flipped left to right",
            )
        )
        batch_op.add_column(
            sa.Column(
                "perceptual_params",
                sa.String(length=64),
                nullable=True,
                comment="How the perceptual hashes were computed (version and settings); NULL for hashes from before it was recorded",
            )
        )


def downgrade() -> None:
    with op.batch_alter_table("images", schema=None) as batch_op:
        batch_op.drop_column("perceptual_params")
        batch_op.drop_column("dhash_mirror")
        batch_op.drop_column("phash_mirror")

    with op.batch_alter_table("duplicate_group_members", schema=None) as batch_op:
        batch_op.drop_column("mirrored")
