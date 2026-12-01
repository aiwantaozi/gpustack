"""Add archive state for post-training datasets."""

import sqlalchemy as sa
from alembic import op

from gpustack.migrations.utils import column_exists

revision = "5c8d261be743"
down_revision = "7e3c1f9a2d04"
branch_labels = None
depends_on = None

_TABLE = "post_training_datasets"
_COLUMN = "archived_at"


def upgrade():
    if not column_exists(_TABLE, _COLUMN):
        op.add_column(_TABLE, sa.Column(_COLUMN, sa.TIMESTAMP(), nullable=True))


def downgrade():
    if column_exists(_TABLE, _COLUMN):
        op.drop_column(_TABLE, _COLUMN)
