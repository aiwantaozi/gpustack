"""Record post-training checkpoints and artifacts stored in S3-compatible storage.

Revision ID: c4e19d283584
Revises: 48794d540b23
"""

import sqlalchemy as sa
from alembic import op

from gpustack.migrations.utils import index_exists, table_exists
from gpustack.schemas.common import UTCDateTime

revision = "c4e19d283584"
down_revision = "48794d540b23"
branch_labels = None
depends_on = None

_JOBS = "post_training_jobs"
_OUTPUTS = "post_training_outputs"
_JOB_INDEX = "ix_post_training_outputs_job_id"
_LOOKUP_INDEX = "ix_post_training_outputs_job_kind_state"


def upgrade():
    if not table_exists(_JOBS):
        return
    if not table_exists(_OUTPUTS):
        op.create_table(
            _OUTPUTS,
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column(
                "job_id",
                sa.Integer(),
                sa.ForeignKey(f"{_JOBS}.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("attempt", sa.Integer(), nullable=False),
            sa.Column("worker_id", sa.Integer()),
            sa.Column("kind", sa.String(length=16), nullable=False),
            sa.Column("name", sa.String(length=256), nullable=False),
            sa.Column("step", sa.Integer()),
            sa.Column("state", sa.String(length=16), nullable=False),
            sa.Column("storage", sa.String(length=16), nullable=False),
            sa.Column("key_prefix", sa.String(length=512), nullable=False),
            sa.Column("files", sa.JSON(), nullable=False),
            sa.Column("multipart", sa.JSON(none_as_null=True)),
            sa.Column("size_bytes", sa.BigInteger(), nullable=False),
            sa.Column("manifest_sha256", sa.String(length=64)),
            sa.Column("created_at", UTCDateTime()),
            sa.Column("completed_at", UTCDateTime()),
        )
    if not index_exists(_OUTPUTS, _JOB_INDEX):
        op.create_index(_JOB_INDEX, _OUTPUTS, ["job_id"])
    if not index_exists(_OUTPUTS, _LOOKUP_INDEX):
        op.create_index(_LOOKUP_INDEX, _OUTPUTS, ["job_id", "kind", "state"])


def downgrade():
    if not table_exists(_OUTPUTS):
        return
    if index_exists(_OUTPUTS, _LOOKUP_INDEX):
        op.drop_index(_LOOKUP_INDEX, table_name=_OUTPUTS)
    op.drop_table(_OUTPUTS)
