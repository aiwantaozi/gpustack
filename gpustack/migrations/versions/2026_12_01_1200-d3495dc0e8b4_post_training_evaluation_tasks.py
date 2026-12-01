"""Persist standalone post-training evaluation tasks and their case reports."""

from alembic import op
import sqlalchemy as sa

from gpustack.migrations.utils import index_exists, table_exists

revision = "d3495dc0e8b4"
down_revision = "8d70a4a92ef1"
branch_labels = None
depends_on = None

_TASKS = "post_training_evaluation_tasks"
_CASES = "post_training_evaluation_cases"


def upgrade():
    if not table_exists(_TASKS):
        op.create_table(
            _TASKS,
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column(
                "owner_principal_id",
                sa.Integer(),
                sa.ForeignKey("principals.id", ondelete="SET NULL"),
            ),
            sa.Column("name", sa.String(120), nullable=False),
            sa.Column("mode", sa.String(16), nullable=False),
            sa.Column("state", sa.String(16), nullable=False),
            sa.Column("config", sa.JSON(), nullable=False),
            sa.Column("targets", sa.JSON(), nullable=False),
            sa.Column("case_count", sa.Integer(), nullable=False),
            sa.Column("completed_cases", sa.Integer(), nullable=False),
            sa.Column("error", sa.Text()),
            sa.Column("summary", sa.JSON(), nullable=False),
            sa.Column("run_token", sa.String(32)),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.Column("updated_at", sa.DateTime(), nullable=False),
            sa.Column("deleted_at", sa.DateTime()),
        )
    for column in ("owner_principal_id", "state"):
        index = f"ix_{_TASKS}_{column}"
        if not index_exists(_TASKS, index):
            op.create_index(index, _TASKS, [column])

    if not table_exists(_CASES):
        op.create_table(
            _CASES,
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column(
                "task_id",
                sa.Integer(),
                sa.ForeignKey(f"{_TASKS}.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("position", sa.Integer(), nullable=False),
            sa.Column("case_key", sa.String(256), nullable=False),
            sa.Column("suite", sa.String(128), nullable=False),
            sa.Column("messages", sa.JSON(), nullable=False),
            sa.Column("reference", sa.JSON(), nullable=False),
            sa.Column("case_metadata", sa.JSON(), nullable=False),
            sa.Column("results", sa.JSON(none_as_null=True)),
            sa.UniqueConstraint("task_id", "position", name="uq_post_training_eval_case_position"),
        )


def downgrade():
    if table_exists(_CASES):
        op.drop_table(_CASES)
    if table_exists(_TASKS):
        op.drop_table(_TASKS)
