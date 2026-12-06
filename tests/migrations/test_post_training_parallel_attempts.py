from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory

_ADDED = {
    "gpu_count",
    "training_options",
    "assigned_gpus",
    "executor",
    "error_category",
    "started_at",
    "heartbeat_at",
    "oom_retry_limit",
    "oom_retries",
    "retry_note",
    "oom_gpu_memory_gib",
}


def _columns(connection):
    return {
        column["name"]: column
        for column in sa.inspect(connection).get_columns("post_training_jobs")
    }


def test_parallel_attempt_migration_keeps_rows_and_is_repeatable():
    migrations = Path(__file__).resolve().parents[2] / "gpustack/migrations"
    scripts = ScriptDirectory(str(migrations))
    revision = scripts.get_revision("f49fc019c821")
    assert revision.down_revision == "be7926d304a8"
    assert scripts.get_heads() == ["f49fc019c821"]
    engine = sa.create_engine("sqlite://")
    try:
        with engine.begin() as connection:
            connection.execute(
                sa.text(
                    "CREATE TABLE post_training_jobs (id INTEGER PRIMARY KEY, "
                    "state VARCHAR(16), max_steps INTEGER NOT NULL)"
                )
            )
            connection.execute(
                sa.text("INSERT INTO post_training_jobs VALUES (7, 'succeeded', 5)")
            )
            with Operations.context(MigrationContext.configure(connection)):
                revision.module.upgrade()
                revision.module.upgrade()
                columns = _columns(connection)
                assert _ADDED <= set(columns)
                assert columns["max_steps"]["nullable"] is True
                assert any(
                    index["name"] == "ix_post_training_jobs_lease"
                    for index in sa.inspect(connection).get_indexes(
                        "post_training_jobs"
                    )
                )
                row = connection.execute(
                    sa.text(
                        "SELECT id, gpu_count, assigned_gpus, error_category, "
                        "oom_retry_limit, oom_retries, retry_note "
                        "FROM post_training_jobs"
                    )
                ).one()
                assert tuple(row) == (7, 1, None, None, 1, 0, None)
                connection.execute(
                    sa.text(
                        "INSERT INTO post_training_jobs (id, state, max_steps) "
                        "VALUES (8, 'queued', NULL)"
                    )
                )
                revision.module.downgrade()
                revision.module.downgrade()
            columns = _columns(connection)
            assert set(columns) == {"id", "state", "max_steps"}
            assert columns["max_steps"]["nullable"] is False
            steps = connection.execute(
                sa.text("SELECT id, max_steps FROM post_training_jobs ORDER BY id")
            ).all()
            assert [tuple(item) for item in steps] == [(7, 5), (8, 5)]
    finally:
        engine.dispose()
