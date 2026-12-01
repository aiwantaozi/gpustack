"""Store source provenance for post-training dataset splits."""

import sqlalchemy as sa
from alembic import op

from gpustack.migrations.utils import column_exists

revision = "2e5dd09ad72f"
down_revision = "a85e91cf99f1"
branch_labels = None
depends_on = None


def upgrade():
    if not column_exists("post_training_datasets", "sources"):
        op.add_column("post_training_datasets", sa.Column("sources", sa.JSON()))


def downgrade():
    if column_exists("post_training_datasets", "sources"):
        op.drop_column("post_training_datasets", "sources")
