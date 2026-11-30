from types import SimpleNamespace

from gpustack.scheduler.scheduler import _worker_admitted
from gpustack.schemas.workers import WorkerStateEnum


def test_training_pool_excluded_from_locked_inference_admission():
    model = SimpleNamespace(cluster_id=5)
    worker = SimpleNamespace(
        cluster_id=5, deleted_at=None, state=WorkerStateEnum.READY, labels={}
    )
    assert _worker_admitted(worker, model, False)
    worker.labels["post-training"] = "enabled"
    assert not _worker_admitted(worker, model, False)
