"""Store training GPU capacity requests and the GPU selected for an attempt."""

import sqlalchemy as sa
from alembic import op

from gpustack.migrations.utils import column_exists, index_exists

revision = "d8b67e13a4fe"
down_revision = "a1c42e09f637"
branch_labels = None
depends_on = None

_TABLE = "post_training_jobs"
_INDEX = "ix_post_training_jobs_queue"
_COLUMN_TYPES = {
    "min_gpu_memory_gib": sa.Integer,
    "assigned_gpu": lambda: sa.JSON(none_as_null=True),
}


def upgrade():
    for name, column_type in _COLUMN_TYPES.items():
        if not column_exists(_TABLE, name):
            op.add_column(_TABLE, sa.Column(name, column_type()))
    if not index_exists(_TABLE, _INDEX):
        op.create_index(_INDEX, _TABLE, ["cluster_id", "state", "id"])


def downgrade():
    if index_exists(_TABLE, _INDEX):
        op.drop_index(_INDEX, table_name=_TABLE)
    for name in reversed(_COLUMN_TYPES):
        if column_exists(_TABLE, name):
            op.drop_column(_TABLE, name)
