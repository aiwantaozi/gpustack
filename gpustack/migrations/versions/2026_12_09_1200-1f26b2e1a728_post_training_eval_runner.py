"""Add eval runner leases and persisted candidate comparisons."""

import sqlalchemy as sa
from alembic import op

from gpustack.migrations.utils import column_exists, index_exists, table_exists
from gpustack.schemas.common import UTCDateTime

revision = "1f26b2e1a728"
down_revision = "c4e19d283584"
branch_labels = None
depends_on = None

_TASKS = "post_training_evaluation_tasks"
_CANDIDATES = "post_training_candidates"
_COMPARISONS = "post_training_candidate_comparisons"
_LEASE_INDEX = f"ix_{_TASKS}_lease_expires_at"


def upgrade():
    if table_exists(_TASKS):
        if not column_exists(_TASKS, "runner_id"):
            op.add_column(_TASKS, sa.Column("runner_id", sa.String(64)))
        if not column_exists(_TASKS, "lease_expires_at"):
            op.add_column(_TASKS, sa.Column("lease_expires_at", UTCDateTime()))
        if not index_exists(_TASKS, _LEASE_INDEX):
            op.create_index(_LEASE_INDEX, _TASKS, ["lease_expires_at"])

    if not table_exists(_CANDIDATES):
        return
    if not table_exists(_COMPARISONS):
        op.create_table(
            _COMPARISONS,
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column(
                "candidate_id", sa.Integer(),
                sa.ForeignKey(f"{_CANDIDATES}.id", ondelete="CASCADE"), nullable=False,
            ),
            sa.Column("job_id", sa.Integer(), nullable=False),
            sa.Column("owner_principal_id", sa.Integer(), nullable=False),
            sa.Column("stage", sa.String(16), nullable=False),
            sa.Column("candidate_version", sa.Integer(), nullable=False),
            sa.Column("state", sa.String(16), nullable=False),
            sa.Column("case_digest", sa.String(64), nullable=False),
            sa.Column("case_count", sa.Integer(), nullable=False),
            sa.Column("completed_cases", sa.Integer(), nullable=False),
            sa.Column("results", sa.JSON(), nullable=False),
            sa.Column("generation", sa.String(64)),
            sa.Column("error", sa.Text()),
            sa.Column("run_token", sa.String(32)),
            sa.Column("runner_id", sa.String(64)),
            sa.Column("lease_expires_at", UTCDateTime()),
            sa.Column("created_by", sa.Integer(), nullable=False),
            sa.Column("created_at", UTCDateTime(), nullable=False),
            sa.Column("updated_at", UTCDateTime(), nullable=False),
        )
    for column in ("candidate_id", "job_id", "state", "lease_expires_at"):
        name = f"ix_{_COMPARISONS}_{column}"
        if not index_exists(_COMPARISONS, name):
            op.create_index(name, _COMPARISONS, [column])


def downgrade():
    if table_exists(_COMPARISONS):
        op.drop_table(_COMPARISONS)
    if table_exists(_TASKS):
        if index_exists(_TASKS, _LEASE_INDEX):
            op.drop_index(_LEASE_INDEX, table_name=_TASKS)
        if column_exists(_TASKS, "lease_expires_at"):
            op.drop_column(_TASKS, "lease_expires_at")
        if column_exists(_TASKS, "runner_id"):
            op.drop_column(_TASKS, "runner_id")
