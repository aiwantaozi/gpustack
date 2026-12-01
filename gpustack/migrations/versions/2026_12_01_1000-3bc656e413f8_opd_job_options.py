"""Store resolved OPD parameters per training job."""

import sqlalchemy as sa
from alembic import op

from gpustack.migrations.utils import column_exists

revision = "3bc656e413f8"
down_revision = "2e5dd09ad72f"
branch_labels = None
depends_on = None


def upgrade():
    if not column_exists("post_training_jobs", "opd_options"):
        op.add_column("post_training_jobs", sa.Column("opd_options", sa.JSON()))


def downgrade():
    if column_exists("post_training_jobs", "opd_options"):
        op.drop_column("post_training_jobs", "opd_options")
