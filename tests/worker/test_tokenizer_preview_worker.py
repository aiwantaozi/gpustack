import json
from types import SimpleNamespace
from unittest.mock import Mock

from gpustack.worker import post_training_tokenizer_preview as preview


def test_preview_runs_on_cpu_with_read_only_inputs(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_MODEL_DIR", "/models/shared")
    create = Mock()
    monkeypatch.setattr(preview, "create_workload", create)
    monkeypatch.setattr(preview, "transform_workload_plan", lambda _, plan: plan)
    monkeypatch.setattr(preview, "get_workload", lambda _: None)
    manager = preview.TrainingTokenizerPreview(Mock(), "runner:test", tmp_path)
    client, worker = Mock(), SimpleNamespace(id=3)
    job = {"id": 9, "recipe": "dpo", "dataset": {"rows": [], "validation_rows": []}}
    client.post.return_value.json.return_value = job

    manager.sync(client, worker)

    plan = create.call_args.args[0]
    container = plan.containers[0]
    mode, config, output = container.execution.args
    assert mode == "--tokenizer-preview"
    assert json.loads((tmp_path / config).read_text()) == job
    assert container.resources == {"cpu": 2, "memory": "3Gi"}
    assert not container.execution.privileged
    assert container.mounts[0].mode == preview.ContainerMountModeEnum.ROX
    assert container.mounts[2].mode == preview.ContainerMountModeEnum.ROX
    assert (tmp_path / output).is_dir()
    assert plan.labels == {"type": "post-training"}


def test_preview_keeps_result_until_server_acknowledges_it(tmp_path, monkeypatch):
    manager = preview.TrainingTokenizerPreview(Mock(), "runner:test", tmp_path)
    name, root = manager._paths(3, "9")
    (root / "input").mkdir(parents=True)
    (root / "output").mkdir()
    (root / "output/tokenizer-preview.json").write_text('{"recipe":"dpo","rows":[]}')
    result = SimpleNamespace(
        state=preview.WorkloadStatusStateEnum.INACTIVE,
        exits=[SimpleNamespace(exit_code=0)],
    )
    delete = Mock()
    get = Mock(side_effect=[result, None])
    monkeypatch.setattr(preview, "get_workload", get)
    monkeypatch.setattr(preview, "delete_workload", delete)
    client = Mock()

    manager._reconcile(client, 3, {"id": 9})

    client.post.assert_called_once_with(
        "/post-training/worker/tokenizer-previews/9/report",
        json={
            "worker_id": 3,
            "state": "succeeded",
            "result": {"recipe": "dpo", "rows": []},
        },
    )
    delete.assert_called_once_with(name)
    assert not root.exists()


def test_preview_worker_does_not_claim_a_training_job(tmp_path, monkeypatch):
    from gpustack.worker.post_training_manager import PostTrainingManager

    monkeypatch.setenv("GPUSTACK_POST_TRAINING_IMAGE", "runner:test")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_TOKENIZER_PREVIEW", "1")
    clientset = Mock()
    worker = SimpleNamespace(
        id=3, labels={"post-training-tokenizer-preview": "enabled"}
    )
    clientset.workers.get.return_value = worker
    client = clientset.http_client.get_httpx_client.return_value
    client.post.return_value.json.return_value = None
    manager = PostTrainingManager(lambda: 3, lambda: clientset, Mock(data_dir=tmp_path))

    manager.sync()

    client.post.assert_called_once_with(
        "/post-training/worker/tokenizer-previews/claim", json={"worker_id": 3}
    )
