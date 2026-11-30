"""Store post-training datasets, assignments and metric events.

Revision ID: 15d84a77ce29
Revises: f8c4a291bd65
"""

from alembic import op
import sqlalchemy as sa

from gpustack.migrations.utils import table_exists

revision = "15d84a77ce29"
down_revision = "f8c4a291bd65"
branch_labels = None
depends_on = None


def _timestamps():
    return (
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.Column("deleted_at", sa.DateTime()),
    )


def upgrade():
    if not table_exists("post_training_datasets"):
        op.create_table(
            "post_training_datasets",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column(
                "owner_principal_id",
                sa.Integer(),
                sa.ForeignKey("principals.id", ondelete="SET NULL"),
            ),
            sa.Column("name", sa.String(120), nullable=False),
            sa.Column("row_count", sa.Integer(), nullable=False),
            sa.Column("validation_row_count", sa.Integer(), nullable=False),
            sa.Column("evaluation_row_count", sa.Integer(), nullable=False),
            sa.Column("rows", sa.JSON(), nullable=False),
            sa.Column("validation_rows", sa.JSON(), nullable=False),
            sa.Column("evaluation_rows", sa.JSON(), nullable=False),
            *_timestamps(),
        )
    if not table_exists("post_training_jobs"):
        op.create_table(
            "post_training_jobs",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column(
                "owner_principal_id",
                sa.Integer(),
                sa.ForeignKey("principals.id", ondelete="SET NULL"),
            ),
            sa.Column(
                "cluster_id",
                sa.Integer(),
                sa.ForeignKey("clusters.id", ondelete="SET NULL"),
            ),
            sa.Column(
                "dataset_id",
                sa.Integer(),
                sa.ForeignKey("post_training_datasets.id"),
                nullable=False,
            ),
            sa.Column(
                "worker_id",
                sa.Integer(),
                sa.ForeignKey("workers.id", ondelete="SET NULL"),
            ),
            sa.Column("name", sa.String(120), nullable=False),
            sa.Column("recipe", sa.String(32), nullable=False),
            sa.Column("model_id", sa.String(512), nullable=False),
            sa.Column("teacher_model_id", sa.String(512)),
            sa.Column("max_steps", sa.Integer(), nullable=False),
            sa.Column("state", sa.String(16), nullable=False),
            sa.Column("attempt", sa.Integer(), nullable=False),
            sa.Column("error", sa.Text()),
            sa.Column("artifact", sa.String(256)),
            sa.Column("checkpoint", sa.String(256)),
            *_timestamps(),
        )
    for key in ("state", "owner_principal_id", "cluster_id", "worker_id"):
        name = f"ix_post_training_jobs_{key}"
        indexes = sa.inspect(op.get_bind()).get_indexes("post_training_jobs")
        if name not in {index["name"] for index in indexes}:
            op.create_index(name, "post_training_jobs", [key])
    if not table_exists("post_training_metrics"):
        op.create_table(
            "post_training_metrics",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column(
                "job_id",
                sa.Integer(),
                sa.ForeignKey("post_training_jobs.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("attempt", sa.Integer(), nullable=False),
            sa.Column("seq", sa.Integer(), nullable=False),
            sa.Column("step", sa.Integer(), nullable=False),
            sa.Column("name", sa.String(96), nullable=False),
            sa.Column("value", sa.Double(), nullable=False),
            sa.UniqueConstraint(
                "job_id", "attempt", "seq", name="uq_post_training_metric_seq"
            ),
        )
    indexes = sa.inspect(op.get_bind()).get_indexes("post_training_metrics")
    if "ix_post_training_metrics_job_id" not in {index["name"] for index in indexes}:
        op.create_index(
            "ix_post_training_metrics_job_id", "post_training_metrics", ["job_id"]
        )


def downgrade():
    for table in (
        "post_training_metrics",
        "post_training_jobs",
        "post_training_datasets",
    ):
        if table_exists(table):
            op.drop_table(table)
