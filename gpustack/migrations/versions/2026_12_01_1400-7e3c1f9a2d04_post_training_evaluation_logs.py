"""Store evaluation task runtime events."""

from alembic import op
import sqlalchemy as sa

from gpustack.migrations.utils import index_exists, table_exists

revision = "7e3c1f9a2d04"
down_revision = "2fc7bc985e4a"
branch_labels = None
depends_on = None

_TABLE = "post_training_evaluation_logs"
_INDEX = "ix_post_training_eval_logs_task_id"


def upgrade():
    if not table_exists(_TABLE):
        op.create_table(
            _TABLE,
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column(
                "task_id",
                sa.Integer(),
                sa.ForeignKey("post_training_evaluation_tasks.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("created_at", sa.TIMESTAMP(), nullable=False),
            sa.Column("level", sa.String(8), nullable=False),
            sa.Column("event", sa.String(32), nullable=False),
            sa.Column("details", sa.JSON(), nullable=False),
        )
    if not index_exists(_TABLE, _INDEX):
        op.create_index(_INDEX, _TABLE, ["task_id", "id"])


def downgrade():
    if table_exists(_TABLE):
        op.drop_table(_TABLE)
