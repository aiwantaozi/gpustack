"""Persist comparison evidence and promotion state for post-training candidates.

Revision ID: a85e91cf99f1
Revises: 15d84a77ce29
"""

from alembic import op
import sqlalchemy as sa

from gpustack.migrations.utils import table_exists

revision = "a85e91cf99f1"
down_revision = "15d84a77ce29"
branch_labels = None
depends_on = None


def upgrade():
    if table_exists("post_training_candidates"):
        return
    op.create_table(
        "post_training_candidates",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "job_id",
            sa.Integer(),
            sa.ForeignKey("post_training_jobs.id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        sa.Column("attempt", sa.Integer(), nullable=False),
        sa.Column("owner_principal_id", sa.Integer(), nullable=False),
        sa.Column("model_id", sa.Integer(), nullable=False),
        sa.Column("model_name", sa.String(120), nullable=False),
        sa.Column("baseline_model_id", sa.Integer(), nullable=False),
        sa.Column("route_id", sa.Integer(), nullable=False),
        sa.Column("route_target_id", sa.Integer(), nullable=False),
        sa.Column("artifact_sha256", sa.String(64), nullable=False),
        sa.Column("adapter_path", sa.String(1024), nullable=False),
        sa.Column("adapter_sha256", sa.String(64), nullable=False),
        sa.Column("baseline_revision", sa.String(64)),
        sa.Column("model_version", sa.String(64), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("state", sa.String(16), nullable=False),
        sa.Column("created_by", sa.Integer(), nullable=False),
        sa.Column("compared_by", sa.Integer()),
        sa.Column("published_by", sa.Integer()),
        sa.Column("rolled_back_by", sa.Integer()),
        sa.Column("baseline_evidence", sa.JSON()),
        sa.Column("candidate_evidence", sa.JSON()),
        sa.Column("published_contract", sa.String(64)),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.Column("deleted_at", sa.DateTime()),
    )


def downgrade():
    if table_exists("post_training_candidates"):
        op.drop_table("post_training_candidates")
