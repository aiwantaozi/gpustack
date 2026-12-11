from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory


def test_eval_runner_migration_upgrades_and_downgrades_after_outputs():
    migrations = Path(__file__).resolve().parents[2] / "gpustack/migrations"
    scripts = ScriptDirectory(str(migrations))
    outputs = scripts.get_revision("c4e19d283584")
    runner = scripts.get_revision(scripts.get_current_head())
    assert runner.down_revision == outputs.revision

    engine = sa.create_engine("sqlite://")
    try:
        with engine.begin() as connection:
            for name in (
                "post_training_jobs",
                "post_training_candidates",
                "post_training_evaluation_tasks",
            ):
                connection.execute(
                    sa.text(f"CREATE TABLE {name} (id INTEGER PRIMARY KEY)")
                )
            connection.execute(
                sa.text("INSERT INTO post_training_evaluation_tasks VALUES (7)")
            )
            with Operations.context(MigrationContext.configure(connection)):
                outputs.module.upgrade()
                runner.module.upgrade()
                runner.module.upgrade()
                _assert_runner_schema(connection)
                assert connection.execute(
                    sa.text(
                        "SELECT id, runner_id, lease_expires_at FROM post_training_evaluation_tasks"
                    )
                ).one() == (7, None, None)
                runner.module.downgrade()
                runner.module.downgrade()
            inspector = sa.inspect(connection)
            assert inspector.has_table("post_training_outputs")
            assert not inspector.has_table("post_training_candidate_comparisons")
            assert [
                column["name"]
                for column in inspector.get_columns("post_training_evaluation_tasks")
            ] == ["id"]
            assert (
                connection.execute(
                    sa.text("SELECT id FROM post_training_evaluation_tasks")
                ).scalar_one()
                == 7
            )
    finally:
        engine.dispose()


def _assert_runner_schema(connection):
    from gpustack.schemas.post_training_candidates import (
        PostTrainingCandidateComparison,
    )

    table = PostTrainingCandidateComparison.__table__
    inspector = sa.inspect(connection)
    assert {column["name"] for column in inspector.get_columns(table.name)} == set(
        table.columns.keys()
    )
    assert {index["name"] for index in inspector.get_indexes(table.name)} == {
        index.name for index in table.indexes
    }
    (candidate_key,) = inspector.get_foreign_keys(table.name)
    assert candidate_key["referred_table"] == "post_training_candidates"
    assert candidate_key["options"]["ondelete"] == "CASCADE"
    assert [
        index["column_names"]
        for index in inspector.get_indexes("post_training_evaluation_tasks")
    ] == [["lease_expires_at"]]
