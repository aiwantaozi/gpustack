"""Store bounded worker-backed tokenizer previews."""

import sqlalchemy as sa
from alembic import op

from gpustack.migrations.utils import index_exists, table_exists

revision = "a1c42e09f637"
down_revision = "5c8d261be743"
branch_labels = None
depends_on = None

_TABLE = "post_training_tokenizer_previews"
_INDEXES = {
    "ix_training_preview_queue": ("cluster_id", "state", "expires_at"),
    "ix_training_preview_lease": ("worker_id", "state", "expires_at"),
    f"ix_{_TABLE}_requested_by": ("requested_by",),
}


def upgrade():
    if not table_exists(_TABLE):
        op.create_table(
            _TABLE,
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("requested_by", sa.Integer(), sa.ForeignKey("principals.id", ondelete="CASCADE"), nullable=False),
            sa.Column("owner_principal_id", sa.Integer(), sa.ForeignKey("principals.id", ondelete="CASCADE"), nullable=False),
            sa.Column("cluster_id", sa.Integer(), sa.ForeignKey("clusters.id", ondelete="CASCADE"), nullable=False),
            sa.Column("dataset_id", sa.Integer(), sa.ForeignKey("post_training_datasets.id", ondelete="CASCADE"), nullable=False),
            sa.Column("worker_id", sa.Integer(), sa.ForeignKey("workers.id", ondelete="SET NULL")),
            sa.Column("recipe", sa.String(16), nullable=False),
            sa.Column("model_id", sa.String(512), nullable=False),
            sa.Column("dpo_options", sa.JSON(none_as_null=True)),
            sa.Column("state", sa.String(16), nullable=False),
            sa.Column("expires_at", sa.DateTime(), nullable=False),
            sa.Column("result", sa.JSON(none_as_null=True)),
            sa.Column("error", sa.String(500)),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.Column("updated_at", sa.DateTime(), nullable=False),
            sa.Column("deleted_at", sa.DateTime()),
        )
    for name, columns in _INDEXES.items():
        if not index_exists(_TABLE, name):
            op.create_index(name, _TABLE, list(columns))


def downgrade():
    if table_exists(_TABLE):
        op.drop_table(_TABLE)
