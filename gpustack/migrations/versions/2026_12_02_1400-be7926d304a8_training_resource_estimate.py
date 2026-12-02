"""Persist the recipe-specific GPU estimate selected at job creation."""

import sqlalchemy as sa
from alembic import op

from gpustack.migrations.utils import column_exists

revision = "be7926d304a8"
down_revision = "d8b67e13a4fe"
branch_labels = None
depends_on = None


def upgrade():
    if not column_exists("post_training_jobs", "resource_estimate"):
        op.add_column("post_training_jobs", sa.Column("resource_estimate", sa.JSON(none_as_null=True)))


def downgrade():
    if column_exists("post_training_jobs", "resource_estimate"):
        op.drop_column("post_training_jobs", "resource_estimate")
