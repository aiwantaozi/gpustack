from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory

_VERSION_COLUMNS = {
    "id",
    "dataset_id",
    "version",
    "storage",
    "state",
    "splits",
    "facts",
    "source",
    "created_by",
    "created_at",
}


def _columns(connection, table):
    return {column["name"] for column in sa.inspect(connection).get_columns(table)}


def test_dataset_version_migration_follows_parallel_attempts_and_is_repeatable():
    migrations = Path(__file__).resolve().parents[2] / "gpustack/migrations"
    scripts = ScriptDirectory(str(migrations))
    revision = scripts.get_revision("48794d540b23")
    # A database already at the parallel-attempts revision must still receive
    # the dataset version schema, so it lives in a later revision.
    assert revision.down_revision == "f49fc019c821"
    assert scripts.get_heads() == ["48794d540b23"]
    engine = sa.create_engine("sqlite://")
    try:
        with engine.begin() as connection:
            connection.execute(
                sa.text("CREATE TABLE principals (id INTEGER PRIMARY KEY)")
            )
            connection.execute(
                sa.text(
                    "CREATE TABLE post_training_datasets (id INTEGER PRIMARY KEY, "
                    "name VARCHAR(120))"
                )
            )
            connection.execute(
                sa.text(
                    "CREATE TABLE post_training_jobs (id INTEGER PRIMARY KEY, "
                    "state VARCHAR(16))"
                )
            )
            connection.execute(
                sa.text("INSERT INTO post_training_jobs VALUES (7, 'succeeded')")
            )
            with Operations.context(MigrationContext.configure(connection)):
                revision.module.upgrade()
                revision.module.upgrade()
                inspector = sa.inspect(connection)
                assert _columns(connection, "post_training_dataset_versions") == (
                    _VERSION_COLUMNS
                )
                assert "latest_version_id" in _columns(
                    connection, "post_training_datasets"
                )
                assert "dataset_version_id" in _columns(
                    connection, "post_training_jobs"
                )
                assert any(
                    key["referred_table"] == "post_training_dataset_versions"
                    and key["constrained_columns"] == ["dataset_version_id"]
                    for key in inspector.get_foreign_keys("post_training_jobs")
                )
                assert any(
                    index["name"] == "ix_post_training_jobs_dataset_version_id"
                    for index in inspector.get_indexes("post_training_jobs")
                )
                assert connection.execute(
                    sa.text("SELECT id, state FROM post_training_jobs")
                ).all() == [(7, "succeeded")]
                revision.module.downgrade()
                revision.module.downgrade()
            inspector = sa.inspect(connection)
            assert "post_training_dataset_versions" not in inspector.get_table_names()
            assert _columns(connection, "post_training_datasets") == {"id", "name"}
            assert _columns(connection, "post_training_jobs") == {"id", "state"}
            assert inspector.get_foreign_keys("post_training_jobs") == []
    finally:
        engine.dispose()
