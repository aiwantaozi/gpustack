"""Store explicit base and teacher model sources for post-training jobs."""

import sqlalchemy as sa
from alembic import op

from gpustack.migrations.utils import column_exists

revision = "2fc7bc985e4a"
down_revision = "d3495dc0e8b4"
branch_labels = None
depends_on = None

_JOBS = "post_training_jobs"
_SOURCE_COLUMNS = ("model_source", "teacher_model_source")


def upgrade():
    for column in _SOURCE_COLUMNS:
        if not column_exists(_JOBS, column):
            op.add_column(_JOBS, sa.Column(column, sa.String(16), nullable=True))


def downgrade():
    for column in reversed(_SOURCE_COLUMNS):
        if column_exists(_JOBS, column):
            op.drop_column(_JOBS, column)
