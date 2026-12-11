"""Worker storage of post-training checkpoints and artifacts in object storage."""

import errno
import hashlib
import io
import json
import logging
import math
import os
import re
import threading
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import httpx
import pytest
from gpustack_runtime.deployer import WorkloadStatusStateEnum

from gpustack.worker import post_training_manager, post_training_outputs
from gpustack.worker.post_training_manager import REPORT_STATE_FILE
from gpustack.worker.post_training_outputs import (
    OutputSnapshotError,
    snapshot_checkpoint,
)
from tests.worker.test_post_training_manager import (
    MODULE,
    _gpu_worker,
    _manager,
    _reports,
    _response,
)

SIGNATURE = "X-Amz-Signature=0123456789abcdefSECRET"
RealClient = httpx.Client
NAME = "checkpoints/checkpoint-6"
RUNNING = SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING, exits=[])


def _url(key, **params):
    query = "&".join(f"{k}={v}" for k, v in params.items())
    return f"https://objects.invalid/{key}?{query + '&' if query else ''}{SIGNATURE}"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Store:
    """An object-store double serving presigned GET, PUT and part uploads."""

    def __init__(self):
        self.objects = {}
        self.parts = {}
        self.requests = []
        self.get_error = None
        self.put_status = 200
        self.block = None

    def handler(self, request):
        key = request.url.path.lstrip("/")
        self.requests.append((request.method, key))
        if request.method == "GET":
            if self.get_error is not None:
                raise self.get_error
            if key not in self.objects:
                return httpx.Response(404)
            return httpx.Response(200, content=self.objects[key])
        body = request.read()
        assert request.headers["Content-Length"] == str(len(body))
        # The server's credentials never reach the object store.
        assert "authorization" not in request.headers
        if self.block is not None:
            self.block.wait(5)
        if self.put_status != 200:
            return httpx.Response(self.put_status)
        number = request.url.params.get("partNumber")
        if number is not None:
            self.parts[(key, int(number))] = body
            return httpx.Response(200, headers={"ETag": f'"{key}-{number}"'})
        self.objects[key] = body
        return httpx.Response(200, headers={"ETag": '"single"'})

    def client(self, **kwargs):
        assert kwargs["timeout"] == 60.0
        return RealClient(transport=httpx.MockTransport(self.handler))


class Server:
    """A GPUStack server double implementing the Worker outputs API."""

    def __init__(self, store, threshold=1 << 30, part_size=4):
        self.store = store
        self.threshold = threshold
        self.part_size = part_size
        self.calls = []
        self.outputs = {}
        self.outputs_status = None

    def post(self, path, json=None, **kwargs):
        self.calls.append((path, json))
        if path == "/post-training/worker/outputs":
            if self.outputs_status is not None:
                return _response(self.outputs_status, {"detail": "sealed"}, path)
            return self._register(path, json)
        match = re.fullmatch(r"/post-training/worker/outputs/(\d+)/complete", path)
        if match:
            return self._complete(path, int(match.group(1)), json)
        return _response(200, {}, path)

    def _register(self, path, body):
        output_id = len(self.outputs) + 1
        prefix = f"jobs/{body['job_id']}/outputs/{output_id}"
        uploads = []
        for item in body["files"]:
            key = f"{prefix}/{item['path']}"
            if item["size_bytes"] <= self.threshold:
                uploads.append(
                    {"path": item["path"], "method": "PUT", "url": _url(key)}
                )
                continue
            count = max(1, math.ceil(item["size_bytes"] / self.part_size))
            uploads.append(
                {
                    "path": item["path"],
                    "method": "MULTIPART",
                    "part_size": self.part_size,
                    "parts": [
                        {"number": n, "url": _url(key, partNumber=n, uploadId="u")}
                        for n in range(1, count + 1)
                    ],
                }
            )
        self.outputs[output_id] = {"request": body, "prefix": prefix}
        return _response(201, {"id": output_id, "uploads": uploads}, path)

    def _complete(self, path, output_id, body):
        output = self.outputs[output_id]
        for entry in body["parts"]:
            key = f"{output['prefix']}/{entry['path']}"
            numbers = range(1, len(entry["etags"]) + 1)
            assert entry["etags"] == [f'"{key}-{n}"' for n in numbers]
            self.store.objects[key] = b"".join(
                self.store.parts[(key, n)] for n in numbers
            )
        for item in output["request"]["files"]:
            data = self.store.objects.get(f"{output['prefix']}/{item['path']}")
            if data is None or len(data) != item["size_bytes"]:
                return _response(422, {"detail": "mismatch"}, path)
        output["complete"] = body
        return _response(200, {"id": output_id, "state": "ready"}, path)

    def registrations(self):
        return [body for path, body in self.calls if path.endswith("/outputs")]


@pytest.fixture(autouse=True)
def no_retry_delay(monkeypatch):
    monkeypatch.setattr(post_training_manager, "DATASET_RETRY_DELAY_SECONDS", 0)
    monkeypatch.setattr(post_training_manager, "OUTPUT_RETRY_DELAY_SECONDS", 0)


@pytest.fixture
def store():
    return Store()


def _job(attempt=2, state="claimed", checkpoint=NAME, source=None):
    job = {
        "id": 9,
        "attempt": attempt,
        "state": state,
        "recipe": "sft-lora",
        "checkpoint": checkpoint,
        "dataset": {"rows": [{"messages": []}], "validation_rows": []},
        "output_storage": "s3",
    }
    if source is not None:
        job["checkpoint_source"] = source
    return job


def _checkpoint_files(step=6, weights=b"adapter-weights"):
    prefix = f"checkpoints/checkpoint-{step}"
    return {
        f"{prefix}/.complete": json.dumps(
            {"step": step, "world_size": 1, "distributed": "ddp"}
        ).encode(),
        f"{prefix}/trainer_state.json": json.dumps({"global_step": step}).encode(),
        f"{prefix}/adapter_model.safetensors": weights,
        f"{prefix}/global_step{step}/optim_states.pt": b"optimizer",
        "input-manifest.json": b'{"identity": "abc"}',
    }


def _source(store, files, name=NAME):
    entries = []
    for path, data in files.items():
        key = f"jobs/9/outputs/1/{path}"
        store.objects[key] = data
        entries.append(
            {
                "path": path,
                "size_bytes": len(data),
                "sha256": _sha(data),
                "url": _url(key),
            }
        )
    return {
        "output_id": 1,
        "name": name,
        "step": 6,
        "manifest_sha256": "0" * 64,
        "files": entries,
    }


def _write(root, files):
    for path, data in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def _launched(manager, job, age=60):
    """Mark the attempt launched ``age`` seconds ago."""
    paths = manager._attempt_paths(4, job)
    paths.inputs.mkdir(parents=True, exist_ok=True)
    (paths.inputs / "job.json").write_text("{}")
    past = (paths.inputs / "job.json").stat().st_mtime - age
    os.utime(paths.inputs / "job.json", (past, past))
    return paths


def _wait(manager, job):
    paths = manager._attempt_paths(4, job)
    for registry in (manager._downloads, manager._uploads):
        task = registry.get(paths.name)
        if task is not None and task.thread is not None:
            task.thread.join(5)


def _sync(manager, server, job, store, workload=None, rounds=1):
    with (
        patch(f"{MODULE}.httpx.Client", side_effect=store.client),
        patch(f"{MODULE}.get_workload", return_value=workload),
        patch(f"{MODULE}.delete_workload") as delete,
        patch(f"{MODULE}._workload_log_tail", return_value=None),
        patch(f"{MODULE}.transform_workload_plan", side_effect=lambda _, plan: plan),
        patch(f"{MODULE}.create_workload") as create,
    ):
        for _ in range(rounds):
            manager._reconcile(server, _gpu_worker(), job)
            _wait(manager, job)
    return SimpleNamespace(create=create, delete=delete)


def _assert_no_secret(server, caplog, paths):
    assert SIGNATURE not in caplog.text and "objects.invalid" not in caplog.text
    assert SIGNATURE not in json.dumps(_reports(server))
    for directory in (paths.inputs, paths.output):
        for item in directory.rglob("*") if directory.exists() else ():
            if item.is_file():
                assert SIGNATURE.encode() not in item.read_bytes()


# Restore before launch


def test_stored_checkpoint_is_downloaded_before_launch(tmp_path, store, caplog):
    caplog.set_level(logging.INFO, logger=MODULE)
    manager = _manager(tmp_path)
    server = Server(store)
    files = _checkpoint_files()
    job = _job(source=_source(store, files))
    paths = manager._attempt_paths(4, job)
    # A stale, uncommitted copy of the checkpoint is replaced.
    (paths.output / NAME).mkdir(parents=True)
    (paths.output / NAME / "partial.bin").write_bytes(b"stale")
    calls = _sync(manager, server, job, store)
    calls.create.assert_not_called()
    calls = _sync(manager, server, job, store)
    calls.create.assert_called_once()
    for path, data in files.items():
        assert (paths.output / path).read_bytes() == data
    assert not (paths.output / NAME / "partial.bin").exists()
    assert not paths.restore.exists()
    document = json.loads((paths.inputs / "job.json").read_text())
    assert "checkpoint_source" not in document
    assert "output_storage" not in document
    assert document["checkpoint"] == NAME
    assert _reports(server) == []
    assert len(store.requests) == len(files)
    _assert_no_secret(server, caplog, paths)


def test_local_checkpoint_matching_the_manifest_is_reused(tmp_path, store):
    manager = _manager(tmp_path)
    server = Server(store)
    files = _checkpoint_files()
    job = _job(source=_source(store, files))
    paths = manager._attempt_paths(4, job)
    _write(paths.output, files)
    calls = _sync(manager, server, job, store)
    calls.create.assert_called_once()
    assert store.requests == []


def test_restore_keeps_the_local_input_manifest(tmp_path, store):
    manager = _manager(tmp_path)
    files = _checkpoint_files()
    job = _job(source=_source(store, files))
    paths = manager._attempt_paths(4, job)
    paths.output.mkdir(parents=True)
    (paths.output / "input-manifest.json").write_bytes(b'{"identity": "local"}')
    calls = _sync(manager, Server(store), job, store, rounds=2)
    calls.create.assert_called_once()
    assert (paths.output / "input-manifest.json").read_bytes() == (
        b'{"identity": "local"}'
    )
    assert (paths.output / NAME / "adapter_model.safetensors").is_file()


def test_cancelled_restore_does_not_publish_the_checkpoint(tmp_path, store):
    files = _checkpoint_files()
    files[f"{NAME}/empty"] = b""
    source = _source(store, files)
    cancel = threading.Event()
    output = tmp_path / "output"
    staging = tmp_path / "restore"

    def cancel_after_last_get(request):
        response = store.handler(request)
        if request.url.path.endswith("/empty"):
            cancel.set()
        return response

    with RealClient(transport=httpx.MockTransport(cancel_after_last_get)) as http:
        with pytest.raises(post_training_outputs.DownloadCancelled):
            post_training_outputs.restore_checkpoint(
                http, source, output, staging, cancel
            )

    assert not (output / NAME).exists()


def test_tampered_checkpoint_fails_the_attempt(tmp_path, store, caplog):
    manager = _manager(tmp_path)
    server = Server(store)
    files = _checkpoint_files()
    job = _job(source=_source(store, files))
    store.objects[f"jobs/9/outputs/1/{NAME}/adapter_model.safetensors"] = b"x" * 15
    calls = _sync(manager, server, job, store, rounds=2)
    calls.create.assert_not_called()
    (report,) = _reports(server)
    assert report["state"] == "failed"
    assert report["error_category"] == "executor"
    assert report["error"] == "The stored checkpoint failed its checksum."
    paths = manager._attempt_paths(4, job)
    assert not (paths.output / NAME).exists()
    assert not paths.restore.exists()
    _assert_no_secret(server, caplog, paths)


def test_checkpoint_download_retries_then_fails_as_network(tmp_path, store, caplog):
    caplog.set_level(logging.INFO, logger=MODULE)
    manager = _manager(tmp_path)
    server = Server(store)
    job = _job(source=_source(store, _checkpoint_files()))
    store.get_error = httpx.ConnectError("failed for " + _url("x"))
    calls = _sync(manager, server, job, store, rounds=3)
    calls.create.assert_not_called()
    assert _reports(server) == []
    _sync(manager, server, job, store)
    (report,) = _reports(server)
    assert report["error_category"] == "network"
    assert "stored checkpoint" in report["error"] and "3 tries" in report["error"]
    _assert_no_secret(server, caplog, manager._attempt_paths(4, job))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s["files"].append({**s["files"][0], "path": "../escape"}),
        lambda s: s["files"].append({**s["files"][0], "path": "other/file"}),
        lambda s: s["files"].__setitem__(0, {**s["files"][0], "url": "file:///x"}),
        lambda s: s.__setitem__("name", "checkpoints/checkpoint-7"),
        lambda s: s.__setitem__(
            "files",
            [f for f in s["files"] if not f["path"].endswith(".complete")],
        ),
    ],
)
def test_malformed_stored_checkpoint_fails_without_downloading(tmp_path, store, mutate):
    manager = _manager(tmp_path)
    server = Server(store)
    source = _source(store, _checkpoint_files())
    mutate(source)
    calls = _sync(manager, server, _job(source=source), store)
    calls.create.assert_not_called()
    (report,) = _reports(server)
    assert report["error_category"] == "executor"
    assert store.requests == []


def test_without_object_storage_the_source_is_ignored(tmp_path, store):
    manager = _manager(tmp_path)
    job = _job(source=_source(store, _checkpoint_files()))
    del job["output_storage"]
    calls = _sync(manager, Server(store), job, store)
    calls.create.assert_called_once()
    assert store.requests == []


# Checkpoint upload while running


def _running(manager, job, files, age=60):
    paths = _launched(manager, job, age)
    _write(paths.output, files)
    return paths


def test_new_checkpoint_is_uploaded_then_reported(tmp_path, store, caplog):
    caplog.set_level(logging.INFO, logger=MODULE)
    manager = _manager(tmp_path)
    server = Server(store)
    job = _job(attempt=1, state="running", checkpoint=None)
    files = _checkpoint_files(step=8)
    paths = _running(manager, job, files)
    _sync(manager, server, job, store, workload=RUNNING)
    # The first report still carries the claim's value: the upload was pending.
    _sync(manager, server, job, store, workload=RUNNING)
    first, second = _reports(server)
    assert first["checkpoint"] is None
    assert second["checkpoint"] == "checkpoints/checkpoint-8"
    (registration,) = server.registrations()
    assert registration["kind"] == "checkpoint"
    assert registration["name"] == "checkpoints/checkpoint-8"
    assert registration["step"] == 8
    assert registration["attempt"] == 1 and registration["worker_id"] == 4
    assert registration["files"] == sorted(
        (
            {"path": path, "size_bytes": len(data), "sha256": _sha(data)}
            for path, data in files.items()
        ),
        key=lambda item: item["path"],
    )
    for path, data in files.items():
        assert store.objects[f"jobs/9/outputs/1/{path}"] == data
    assert not (paths.upload / "checkpoint-8").exists()
    progress = json.loads((paths.inputs / REPORT_STATE_FILE).read_text())
    assert progress["uploaded_checkpoint"] == "checkpoints/checkpoint-8"
    # Nothing newer: no second upload.
    _sync(manager, server, job, store, workload=RUNNING)
    assert len(server.registrations()) == 1
    _assert_no_secret(server, caplog, paths)


def test_large_files_upload_in_parts_and_complete_with_etags(tmp_path, store):
    manager = _manager(tmp_path)
    server = Server(store, threshold=10, part_size=4)
    job = _job(attempt=1, state="running", checkpoint=None)
    files = _checkpoint_files(step=2, weights=b"0123456789abcdefghij-")
    _running(manager, job, files)
    _sync(manager, server, job, store, workload=RUNNING)
    complete = server.outputs[1]["complete"]
    by_path = {entry["path"]: entry["etags"] for entry in complete["parts"]}
    weights = f"{NAME.replace('6', '2')}/adapter_model.safetensors"
    assert len(by_path[weights]) == 6
    key = f"jobs/9/outputs/1/{weights}"
    assert store.objects[key] == files[weights]
    assert complete["job_id"] == 9 and complete["attempt"] == 1


def test_checkpoints_from_before_the_launch_are_not_uploaded(tmp_path, store):
    manager = _manager(tmp_path)
    server = Server(store)
    job = _job(attempt=2, state="running", checkpoint=NAME)
    paths = manager._attempt_paths(4, job)
    _write(paths.output, _checkpoint_files(step=8))
    _launched(manager, job, age=-60)
    _sync(manager, server, job, store, workload=RUNNING)
    assert server.registrations() == []
    (report,) = _reports(server)
    assert report["checkpoint"] == NAME


def test_failed_uploads_give_up_and_keep_the_recorded_checkpoint(
    tmp_path, store, caplog
):
    caplog.set_level(logging.INFO, logger=MODULE)
    manager = _manager(tmp_path)
    server = Server(store)
    store.put_status = 500
    job = _job(attempt=2, state="running", checkpoint=NAME)
    paths = _running(manager, job, _checkpoint_files(step=8))
    _sync(manager, server, job, store, workload=RUNNING, rounds=3)
    assert len(server.registrations()) == 3
    assert [r["checkpoint"] for r in _reports(server)] == [NAME] * 3
    assert not (paths.upload / "checkpoint-8").exists()
    assert caplog.text.count("try ") == 3
    _assert_no_secret(server, caplog, paths)


def test_restarted_worker_does_not_upload_a_stored_checkpoint_again(tmp_path, store):
    job = _job(attempt=1, state="running", checkpoint=None)
    manager = _manager(tmp_path)
    paths = _running(manager, job, _checkpoint_files(step=8))
    (paths.inputs / REPORT_STATE_FILE).write_text(
        json.dumps({"attempt": 1, "uploaded_checkpoint": "checkpoints/checkpoint-8"})
    )
    server = Server(store)
    _sync(manager, server, job, store, workload=RUNNING)
    assert server.registrations() == []
    (report,) = _reports(server)
    assert report["checkpoint"] == "checkpoints/checkpoint-8"


# Terminal reports


FAILED = SimpleNamespace(
    state=WorkloadStatusStateEnum.FAILED, exits=[SimpleNamespace(exit_code=1)]
)


def test_failed_attempt_waits_for_its_last_checkpoint(tmp_path, store):
    manager = _manager(tmp_path)
    server = Server(store)
    store.block = threading.Event()
    job = _job(attempt=2, state="running", checkpoint=NAME)
    paths = _running(manager, job, _checkpoint_files(step=8))
    with patch(f"{MODULE}.httpx.Client", side_effect=store.client):
        delete = _blocking_sync(manager, server, job, store, FAILED)
        try:
            assert _reports(server) == []
            delete.assert_not_called()
        finally:
            store.block.set()
            _wait(manager, job)
    calls = _sync(manager, server, job, store, workload=FAILED)
    (report,) = _reports(server)
    assert report["state"] == "failed"
    assert report["checkpoint"] == "checkpoints/checkpoint-8"
    calls.delete.assert_called_once()
    assert not paths.upload.exists() and not paths.inputs.exists()


def _blocking_sync(manager, server, job, store, workload):
    """Reconcile once without waiting for the upload thread."""
    with (
        patch(f"{MODULE}.httpx.Client", side_effect=store.client),
        patch(f"{MODULE}.get_workload", return_value=workload),
        patch(f"{MODULE}.delete_workload") as delete,
        patch(f"{MODULE}._workload_log_tail", return_value=None),
    ):
        manager._reconcile(server, _gpu_worker(), job)
    return delete


def test_terminal_report_stops_waiting_at_the_deadline(
    tmp_path, store, monkeypatch, caplog
):
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_FINAL_UPLOAD_SECONDS", "0")
    manager = _manager(tmp_path)
    server = Server(store)
    store.block = threading.Event()
    job = _job(attempt=2, state="running", checkpoint=NAME)
    _running(manager, job, _checkpoint_files(step=8))
    _blocking_sync(manager, server, job, store, FAILED)
    assert _reports(server) == []
    uploads = manager._uploads[manager._attempt_paths(4, job).name]
    delete = _blocking_sync(manager, server, job, store, FAILED)
    (report,) = _reports(server)
    assert report["checkpoint"] == NAME
    delete.assert_called_once()
    assert uploads.stop.is_set()
    store.block.set()
    uploads.thread.join(5)
    assert "before its last checkpoint was stored" in caplog.text


def test_sealed_attempt_reports_without_uploading(tmp_path, store):
    manager = _manager(tmp_path)
    server = Server(store)
    server.outputs_status = 409
    job = _job(attempt=2, state="running", checkpoint=NAME)
    _running(manager, job, _checkpoint_files(step=8))
    _sync(manager, server, job, store, workload=FAILED, rounds=2)
    assert len(server.registrations()) == 1
    (report,) = _reports(server)
    assert report["state"] == "failed" and report["checkpoint"] == NAME


def test_cancelled_attempt_stores_the_checkpoint_saved_on_stop(tmp_path, store):
    manager = _manager(tmp_path)
    server = Server(store)
    job = _job(attempt=2, state="cancelling", checkpoint=NAME)
    paths = _launched(manager, job)
    (paths.output).mkdir(parents=True, exist_ok=True)
    (paths.output / "training.log").write_text("stopping\n")
    gone = iter([RUNNING, None])
    with (
        patch(f"{MODULE}.get_workload", side_effect=lambda _: next(gone)),
        patch(f"{MODULE}.delete_workload") as delete,
        patch(f"{MODULE}._workload_log_tail", return_value=None),
    ):
        # The runner saves on SIGTERM while the workload is deleted.
        delete.side_effect = lambda _: _write(paths.output, _checkpoint_files(step=8))
        with patch(f"{MODULE}.httpx.Client", side_effect=store.client):
            manager._reconcile(server, _gpu_worker(), job)
            _wait(manager, job)
    delete.assert_called_once()
    assert _reports(server) == []
    _sync(manager, server, job, store)
    (report,) = _reports(server)
    assert report["state"] == "cancelled"
    assert report["checkpoint"] == "checkpoints/checkpoint-8"
    assert report["logs"] == "stopping\n"


# Artifact


def _succeeded(manager, job):
    paths = _launched(manager, job)
    adapter = paths.output / "adapter-2-x"
    adapter.mkdir(parents=True)
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter / "adapter_config.json").write_text('{"r": 8}')
    (paths.output / "result.json").write_text(
        json.dumps({"attempt": job["attempt"], "artifact": "adapter-2-x"})
    )
    return paths


def test_artifact_is_stored_before_the_success_report(tmp_path, store, caplog):
    caplog.set_level(logging.INFO, logger=MODULE)
    manager = _manager(tmp_path)
    server = Server(store)
    job = _job(attempt=2, state="running", checkpoint=NAME)
    paths = _succeeded(manager, job)
    done = SimpleNamespace(state=WorkloadStatusStateEnum.INACTIVE, exits=[])
    calls = _sync(manager, server, job, store, workload=done)
    assert _reports(server) == []
    calls.delete.assert_not_called()
    calls = _sync(manager, server, job, store, workload=done)
    (report,) = _reports(server)
    assert report["state"] == "succeeded" and report["artifact"] == "adapter-2-x"
    calls.delete.assert_called_once()
    (registration,) = server.registrations()
    assert registration["kind"] == "artifact"
    assert registration["name"] == "adapter-2-x"
    assert registration["step"] is None
    (item,) = registration["files"]
    archive = store.objects["jobs/9/outputs/1/artifact.zip"]
    assert item == {
        "path": "artifact.zip",
        "size_bytes": len(archive),
        "sha256": _sha(archive),
    }
    with ZipFile(io.BytesIO(archive)) as bundle:
        assert bundle.read("adapter_model.safetensors") == b"weights"
        assert bundle.read("adapter_config.json") == b'{"r": 8}'
    assert not any(path.endswith("/artifact") for path, _ in server.calls)
    assert not paths.upload.exists()
    _assert_no_secret(server, caplog, paths)


def test_artifact_rejected_by_storage_fails_the_attempt(tmp_path, store):
    manager = _manager(tmp_path)
    server = Server(store)
    server.outputs_status = 413
    job = _job(attempt=2, state="running", checkpoint=NAME)
    _succeeded(manager, job)
    done = SimpleNamespace(state=WorkloadStatusStateEnum.INACTIVE, exits=[])

    calls = _sync(manager, server, job, store, workload=done, rounds=2)

    (report,) = _reports(server)
    assert report["state"] == "failed"
    assert report["error_category"] == "executor"
    assert "Training artifact" in report["error"]
    assert "413" in report["error"]
    assert report["checkpoint"] == NAME
    assert report["artifact"] is None
    calls.delete.assert_called_once()


def test_stalled_artifact_upload_releases_the_attempt_at_the_deadline(
    tmp_path, store, monkeypatch
):
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_FINAL_UPLOAD_SECONDS", "0")
    manager = _manager(tmp_path)
    server = Server(store)
    store.block = threading.Event()
    job = _job(attempt=2, state="running", checkpoint=NAME)
    paths = _succeeded(manager, job)
    done = SimpleNamespace(state=WorkloadStatusStateEnum.INACTIVE, exits=[])

    with patch(f"{MODULE}.httpx.Client", side_effect=store.client):
        _blocking_sync(manager, server, job, store, done)
        uploads = manager._uploads[paths.name]
        try:
            delete = _blocking_sync(manager, server, job, store, done)
            (report,) = _reports(server)
            assert report["state"] == "failed"
            assert report["checkpoint"] == NAME
            assert "timed out" in report["error"]
            assert uploads.stop.is_set()
            delete.assert_called_once()
        finally:
            store.block.set()
            uploads.thread.join(5)


def test_without_object_storage_the_artifact_goes_to_the_server(tmp_path, store):
    manager = _manager(tmp_path)
    job = _job(attempt=1, state="running", checkpoint=None)
    del job["output_storage"]
    _succeeded(manager, job)
    done = SimpleNamespace(state=WorkloadStatusStateEnum.INACTIVE, exits=[])
    server = Server(store)
    with patch.object(manager, "_upload_artifact") as legacy:
        _sync(manager, server, job, store, workload=done)
    legacy.assert_called_once()
    (report,) = _reports(server)
    assert report["state"] == "succeeded"
    assert server.registrations() == []


# Cleanup and snapshots


def test_inactive_attempt_removes_upload_and_restore_directories(tmp_path):
    manager = _manager(tmp_path)
    stale = manager._paths(4, 2, 1)
    for directory in (stale.upload, stale.restore):
        directory.mkdir(parents=True)
    uploads = post_training_manager._OutputUploads()
    manager._uploads[stale.name] = uploads
    with patch(f"{MODULE}.list_workloads", return_value=[]):
        manager._remove_inactive(4, [])
    assert not stale.upload.exists() and not stale.restore.exists()
    assert uploads.stop.is_set() and manager._uploads == {}


def test_snapshot_copies_when_hard_links_are_impossible(tmp_path):
    output = tmp_path / "output"
    files = _checkpoint_files()
    _write(output, files)

    def cross_device(*args, **kwargs):
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    with patch.object(post_training_outputs.os, "link", side_effect=cross_device):
        snapshot_checkpoint(output, NAME, tmp_path / "snapshot")
    for path, data in files.items():
        assert (tmp_path / "snapshot" / path).read_bytes() == data


def test_snapshot_rejects_symlinks(tmp_path):
    output = tmp_path / "output"
    _write(output, _checkpoint_files())
    (output / NAME / "link").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(OutputSnapshotError):
        snapshot_checkpoint(output, NAME, tmp_path / "snapshot")
