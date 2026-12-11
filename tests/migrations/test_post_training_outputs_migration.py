from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory

from gpustack.schemas.post_training import PostTrainingOutput


def test_outputs_migration_preserves_existing_jobs_and_is_repeatable():
    migrations = Path(__file__).resolve().parents[2] / "gpustack/migrations"
    scripts = ScriptDirectory(str(migrations))
    revision = scripts.get_revision("c4e19d283584")
    assert revision.down_revision == "48794d540b23"
    table = PostTrainingOutput.__table__

    engine = sa.create_engine("sqlite://")
    try:
        with engine.begin() as connection:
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
                assert {
                    column["name"] for column in inspector.get_columns(table.name)
                } == set(table.columns.keys())
                assert {
                    index["name"] for index in inspector.get_indexes(table.name)
                } == {index.name for index in table.indexes}
                (job_key,) = inspector.get_foreign_keys(table.name)
                assert job_key["referred_table"] == "post_training_jobs"
                assert job_key["constrained_columns"] == ["job_id"]
                assert job_key["options"]["ondelete"] == "CASCADE"
                revision.module.downgrade()
                revision.module.downgrade()
            assert not sa.inspect(connection).has_table(table.name)
            assert connection.execute(
                sa.text("SELECT id, state FROM post_training_jobs")
            ).all() == [(7, "succeeded")]
    finally:
        engine.dispose()
