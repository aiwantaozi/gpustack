from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory


def test_dataset_archive_migration_preserves_existing_inputs_and_is_repeatable():
    migrations = Path(__file__).resolve().parents[2] / "gpustack/migrations"
    revision = ScriptDirectory(str(migrations)).get_revision("5c8d261be743")
    engine = sa.create_engine("sqlite://")
    try:
        with engine.begin() as connection:
            connection.execute(
                sa.text("CREATE TABLE post_training_datasets (id INT, name TEXT)")
            )
            connection.execute(
                sa.text("INSERT INTO post_training_datasets VALUES (7, 'Saved input')")
            )
            with Operations.context(MigrationContext.configure(connection)):
                revision.module.upgrade()
                revision.module.upgrade()
                row = connection.execute(
                    sa.text("SELECT id, name, archived_at FROM post_training_datasets")
                ).one()
                assert tuple(row) == (7, "Saved input", None)
                revision.module.downgrade()
                revision.module.downgrade()
            columns = sa.inspect(connection).get_columns("post_training_datasets")
            assert [column["name"] for column in columns] == ["id", "name"]
    finally:
        engine.dispose()
