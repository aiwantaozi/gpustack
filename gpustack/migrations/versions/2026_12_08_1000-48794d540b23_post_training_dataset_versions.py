"""Store versioned post-training datasets kept in S3-compatible object storage.

Existing inline datasets keep their rows and read as a virtual version 1.
"""

import sqlalchemy as sa
from alembic import op

from gpustack.migrations.utils import column_exists, index_exists, table_exists
from gpustack.schemas.common import UTCDateTime

revision = "48794d540b23"
down_revision = "f49fc019c821"
branch_labels = None
depends_on = None

_JOBS = "post_training_jobs"
_DATASETS = "post_training_datasets"
_VERSIONS = "post_training_dataset_versions"
_VERSION_COLUMN = "dataset_version_id"
_VERSION_INDEX = "ix_post_training_jobs_dataset_version_id"
_VERSION_FK = "fk_post_training_jobs_dataset_version_id"
_VERSION_STATE_INDEX = "ix_post_training_dataset_versions_state"
_VERSION_DATASET_INDEX = "ix_post_training_dataset_versions_dataset_id"


def upgrade():
    if not table_exists(_DATASETS):
        return
    if not table_exists(_VERSIONS):
        op.create_table(
            _VERSIONS,
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column(
                "dataset_id",
                sa.Integer(),
                sa.ForeignKey(f"{_DATASETS}.id"),
                nullable=False,
            ),
            sa.Column("version", sa.Integer(), nullable=False),
            sa.Column("storage", sa.String(length=16), nullable=False),
            sa.Column("state", sa.String(length=16), nullable=False),
            sa.Column("splits", sa.JSON(), nullable=False),
            sa.Column("facts", sa.JSON(none_as_null=True)),
            sa.Column("source", sa.JSON(none_as_null=True)),
            sa.Column(
                "created_by",
                sa.Integer(),
                sa.ForeignKey("principals.id", ondelete="SET NULL"),
            ),
            sa.Column("created_at", UTCDateTime()),
            sa.UniqueConstraint(
                "dataset_id", "version", name="uq_post_training_dataset_version"
            ),
        )
    if not index_exists(_VERSIONS, _VERSION_DATASET_INDEX):
        op.create_index(_VERSION_DATASET_INDEX, _VERSIONS, ["dataset_id"])
    if not index_exists(_VERSIONS, _VERSION_STATE_INDEX):
        op.create_index(_VERSION_STATE_INDEX, _VERSIONS, ["state"])
    if not column_exists(_DATASETS, "latest_version_id"):
        op.add_column(_DATASETS, sa.Column("latest_version_id", sa.Integer()))
    if table_exists(_JOBS) and not column_exists(_JOBS, _VERSION_COLUMN):
        with op.batch_alter_table(_JOBS) as batch:
            batch.add_column(sa.Column(_VERSION_COLUMN, sa.Integer()))
            batch.create_foreign_key(_VERSION_FK, _VERSIONS, [_VERSION_COLUMN], ["id"])
    if table_exists(_JOBS) and not index_exists(_JOBS, _VERSION_INDEX):
        op.create_index(_VERSION_INDEX, _JOBS, [_VERSION_COLUMN])


def downgrade():
    if table_exists(_JOBS) and index_exists(_JOBS, _VERSION_INDEX):
        op.drop_index(_VERSION_INDEX, table_name=_JOBS)
    if table_exists(_JOBS) and column_exists(_JOBS, _VERSION_COLUMN):
        foreign_keys = {
            key["name"] for key in sa.inspect(op.get_bind()).get_foreign_keys(_JOBS)
        }
        with op.batch_alter_table(_JOBS) as batch:
            if _VERSION_FK in foreign_keys:
                batch.drop_constraint(_VERSION_FK, type_="foreignkey")
            batch.drop_column(_VERSION_COLUMN)
    if table_exists(_DATASETS) and column_exists(_DATASETS, "latest_version_id"):
        op.drop_column(_DATASETS, "latest_version_id")
    if table_exists(_VERSIONS):
        op.drop_table(_VERSIONS)
