"""Store multi-GPU requests, unified options, executor identity, attempt leases
and automatic out-of-memory retries."""

import sqlalchemy as sa
from alembic import op

from gpustack.migrations.utils import column_exists, index_exists
from gpustack.schemas.common import UTCDateTime

revision = "f49fc019c821"
down_revision = "be7926d304a8"
branch_labels = None
depends_on = None

_TABLE = "post_training_jobs"
_LEASE_INDEX = "ix_post_training_jobs_lease"
_COLUMNS = {
    "gpu_count": lambda: sa.Column(
        "gpu_count", sa.Integer(), nullable=False, server_default="1"
    ),
    "training_options": lambda: sa.Column(
        "training_options", sa.JSON(none_as_null=True)
    ),
    "assigned_gpus": lambda: sa.Column("assigned_gpus", sa.JSON(none_as_null=True)),
    "executor": lambda: sa.Column("executor", sa.JSON(none_as_null=True)),
    "error_category": lambda: sa.Column("error_category", sa.String(length=32)),
    "started_at": lambda: sa.Column("started_at", UTCDateTime()),
    "heartbeat_at": lambda: sa.Column("heartbeat_at", UTCDateTime()),
    "oom_retry_limit": lambda: sa.Column(
        "oom_retry_limit", sa.Integer(), nullable=False, server_default="1"
    ),
    "oom_retries": lambda: sa.Column(
        "oom_retries", sa.Integer(), nullable=False, server_default="0"
    ),
    "retry_note": lambda: sa.Column("retry_note", sa.Text()),
    "oom_gpu_memory_gib": lambda: sa.Column("oom_gpu_memory_gib", sa.Integer()),
}
# Legacy rows always ran a fixed number of optimizer steps.
_LEGACY_MAX_STEPS = 5


def _max_steps_nullable() -> bool:
    inspector = sa.inspect(op.get_bind())
    return next(
        column["nullable"]
        for column in inspector.get_columns(_TABLE)
        if column["name"] == "max_steps"
    )


def upgrade():
    for name, column in _COLUMNS.items():
        if not column_exists(_TABLE, name):
            op.add_column(_TABLE, column())
    if not index_exists(_TABLE, _LEASE_INDEX):
        op.create_index(_LEASE_INDEX, _TABLE, ["state", "heartbeat_at"])
    # Epoch-based jobs leave max_steps empty.
    if not _max_steps_nullable():
        with op.batch_alter_table(_TABLE) as batch:
            batch.alter_column(
                "max_steps", existing_type=sa.Integer(), nullable=True
            )


def downgrade():
    if _max_steps_nullable():
        # Epoch-based jobs cannot be expressed in the older schema; give them the
        # legacy default so the NOT NULL constraint can be restored.
        op.execute(
            sa.text(
                f"UPDATE {_TABLE} SET max_steps = {_LEGACY_MAX_STEPS} "
                "WHERE max_steps IS NULL"
            )
        )
        with op.batch_alter_table(_TABLE) as batch:
            batch.alter_column(
                "max_steps", existing_type=sa.Integer(), nullable=False
            )
    if index_exists(_TABLE, _LEASE_INDEX):
        op.drop_index(_LEASE_INDEX, table_name=_TABLE)
    for name in reversed(list(_COLUMNS)):
        if column_exists(_TABLE, name):
            op.drop_column(_TABLE, name)
