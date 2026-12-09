"""Worker download of object-storage dataset splits before a training launch."""

import hashlib
import json
import logging
from unittest.mock import patch

import httpx
import pytest

from gpustack.worker import post_training_manager
from tests.worker.test_post_training_manager import (
    MODULE,
    _client,
    _gpu_worker,
    _manager,
    _reports,
)

SIGNATURE = "X-Amz-Signature=0123456789abcdefSECRET"
TRAIN = b'{"messages": [{"role": "user", "content": "q"}]}\n'
VALIDATION = b'{"messages": [{"role": "user", "content": "v"}]}\n'
RealClient = httpx.Client


def _url(name):
    return f"https://s3.example/bucket/{name}.jsonl?{SIGNATURE}"


def _split(name, data, **overrides):
    return {
        "url": _url(name),
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
        "row_count": 1,
        **overrides,
    }


def _job(splits, attempt=1):
    return {
        "id": 9,
        "attempt": attempt,
        "state": "claimed",
        "recipe": "sft-lora",
        "dataset": {"id": 3, "version": 2, "storage": "s3", "splits": splits},
    }


class Storage:
    """An object-storage double serving bodies by split name."""

    def __init__(self, bodies):
        self.bodies = bodies
        self.requested = []
        self.error = None
        self.status = 200

    def handler(self, request):
        name = request.url.path.rsplit("/", 1)[-1].removesuffix(".jsonl")
        self.requested.append(name)
        if self.error is not None:
            raise self.error
        return httpx.Response(self.status, content=self.bodies[name])

    def client(self, **kwargs):
        assert kwargs["timeout"] == 60.0
        return RealClient(transport=httpx.MockTransport(self.handler))


@pytest.fixture(autouse=True)
def no_retry_delay(monkeypatch):
    monkeypatch.setattr(post_training_manager, "DATASET_RETRY_DELAY_SECONDS", 0)


def _sync(manager, client, job, storage, rounds=1):
    """Reconcile ``rounds`` times, letting each started download finish."""
    with (
        patch(f"{MODULE}.httpx.Client", side_effect=storage.client),
        patch(f"{MODULE}.get_workload", return_value=None),
        patch(f"{MODULE}.transform_workload_plan", side_effect=lambda _, plan: plan),
        patch(f"{MODULE}.create_workload") as create,
    ):
        for _ in range(rounds):
            manager._reconcile(client, _gpu_worker(), job)
            download = manager._downloads.get(manager._attempt_paths(4, job).name)
            if download is not None and download.thread is not None:
                download.thread.join(5)
    return create


def _assert_no_secret(client, caplog, paths):
    assert SIGNATURE not in json.dumps(client.calls)
    assert "s3.example" not in caplog.text and SIGNATURE not in caplog.text
    if (paths.inputs / "job.json").exists():
        assert "s3.example" not in (paths.inputs / "job.json").read_text()


def test_downloaded_splits_replace_urls_with_paths(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger=MODULE)
    manager = _manager(tmp_path)
    client = _client()
    storage = Storage({"train": TRAIN, "validation": VALIDATION})
    job = _job(
        {
            "train": _split("train", TRAIN),
            "validation": _split("validation", VALIDATION),
        }
    )
    create = _sync(manager, client, job, storage)
    # The first sync only starts the download; the container waits for it.
    create.assert_not_called()
    create = _sync(manager, client, job, storage)
    create.assert_called_once()
    paths = manager._attempt_paths(4, job)
    document = json.loads((paths.inputs / "job.json").read_text())
    assert document["dataset"] == {
        "id": 3,
        "version": 2,
        "storage": "s3",
        "splits": {
            name: {
                "sha256": hashlib.sha256(data).hexdigest(),
                "size_bytes": len(data),
                "row_count": 1,
                "path": f"dataset-{name}.jsonl",
            }
            for name, data in (("train", TRAIN), ("validation", VALIDATION))
        },
    }
    for name, data in (("train", TRAIN), ("validation", VALIDATION)):
        target = paths.inputs / f"dataset-{name}.jsonl"
        assert target.read_bytes() == data
        assert target.stat().st_mode & 0o777 == 0o600
    assert sorted(storage.requested) == ["train", "validation"]
    assert list(paths.inputs.glob("*.part")) == []
    assert _reports(client) == []
    assert manager._downloads == {}
    _assert_no_secret(client, caplog, paths)


def test_checksum_mismatch_fails_the_attempt_as_input(tmp_path, caplog):
    manager = _manager(tmp_path)
    client = _client()
    storage = Storage({"train": b'{"tampered": true}\n'})
    job = _job({"train": _split("train", TRAIN, size_bytes=19)})
    create = _sync(manager, client, job, storage, rounds=2)
    create.assert_not_called()
    (report,) = _reports(client)
    assert report["state"] == "failed"
    assert report["error_category"] == "input"
    assert "checksum" in report["error"]
    paths = manager._attempt_paths(4, job)
    assert not paths.inputs.exists()
    _assert_no_secret(client, caplog, paths)


def test_download_larger_than_recorded_size_is_aborted(tmp_path, caplog):
    manager = _manager(tmp_path)
    client = _client()
    storage = Storage({"train": TRAIN + b"x" * (2 * 1024 * 1024)})
    job = _job({"train": _split("train", TRAIN)})
    create = _sync(manager, client, job, storage, rounds=2)
    create.assert_not_called()
    (report,) = _reports(client)
    assert report["error_category"] == "input"
    assert "larger than its recorded size" in report["error"]
    _assert_no_secret(client, caplog, manager._attempt_paths(4, job))


@pytest.mark.parametrize(
    "error, status, reason",
    [
        (httpx.ConnectError("failed for " + _url("train")), 200, "ConnectError"),
        (httpx.ReadTimeout("timed out"), 200, "ReadTimeout"),
        (None, 403, "HTTP 403"),
    ],
)
def test_network_failures_retry_then_fail_as_network(
    tmp_path, caplog, error, status, reason
):
    caplog.set_level(logging.INFO, logger=MODULE)
    manager = _manager(tmp_path)
    client = _client()
    storage = Storage({"train": TRAIN})
    storage.error, storage.status = error, status
    job = _job({"train": _split("train", TRAIN)})
    # Each failed try leaves the container unstarted and is retried next sync.
    create = _sync(manager, client, job, storage, rounds=3)
    create.assert_not_called()
    assert _reports(client) == []
    assert storage.requested == ["train"] * 3
    create = _sync(manager, client, job, storage)
    create.assert_not_called()
    (report,) = _reports(client)
    assert report["state"] == "failed"
    assert report["error_category"] == "network"
    assert reason in report["error"] and "3 tries" in report["error"]
    assert caplog.text.count("try ") == 3
    _assert_no_secret(client, caplog, manager._attempt_paths(4, job))


def test_recovered_download_launches_after_a_failed_try(tmp_path):
    manager = _manager(tmp_path)
    client = _client()
    storage = Storage({"train": TRAIN})
    storage.error = httpx.ConnectError("refused")
    job = _job({"train": _split("train", TRAIN)})
    _sync(manager, client, job, storage)
    storage.error = None
    create = _sync(manager, client, job, storage, rounds=2)
    create.assert_called_once()
    assert _reports(client) == []


def test_verified_files_on_disk_are_reused(tmp_path):
    manager = _manager(tmp_path)
    client = _client()
    job = _job({"train": _split("train", TRAIN)})
    paths = manager._attempt_paths(4, job)
    paths.inputs.mkdir(parents=True)
    (paths.inputs / "dataset-train.jsonl").write_bytes(TRAIN)
    storage = Storage({"train": TRAIN})
    create = _sync(manager, client, job, storage, rounds=2)
    create.assert_called_once()
    assert storage.requested == []
    # A file that no longer matches is downloaded again.
    other = _job({"train": _split("train", TRAIN)}, attempt=2)
    other_paths = manager._attempt_paths(4, other)
    other_paths.inputs.mkdir(parents=True)
    (other_paths.inputs / "dataset-train.jsonl").write_bytes(VALIDATION)
    _sync(manager, client, other, storage, rounds=2)
    assert storage.requested == ["train"]
    assert (other_paths.inputs / "dataset-train.jsonl").read_bytes() == TRAIN


def test_evaluation_split_is_never_downloaded(tmp_path, caplog):
    manager = _manager(tmp_path)
    client = _client()
    storage = Storage({"train": TRAIN, "evaluation": b"held-out\n"})
    job = _job(
        {
            "train": _split("train", TRAIN),
            "evaluation": _split("evaluation", b"held-out\n"),
        }
    )
    create = _sync(manager, client, job, storage, rounds=2)
    create.assert_called_once()
    assert storage.requested == ["train"]
    paths = manager._attempt_paths(4, job)
    document = json.loads((paths.inputs / "job.json").read_text())
    assert set(document["dataset"]["splits"]) == {"train"}
    assert not (paths.inputs / "dataset-evaluation.jsonl").exists()
    assert caplog.text.count("Ignoring the evaluation dataset split") == 1


@pytest.mark.parametrize(
    "splits",
    [
        {"validation": _split("validation", VALIDATION)},
        {"train": {**_split("train", TRAIN), "url": "file:///etc/passwd"}},
        {"train": {**_split("train", TRAIN), "sha256": "abc"}},
        {"train": {**_split("train", TRAIN), "size_bytes": -1}},
    ],
)
def test_malformed_splits_fail_as_input_without_downloading(tmp_path, splits):
    manager = _manager(tmp_path)
    client = _client()
    storage = Storage({})
    create = _sync(manager, client, _job(splits), storage)
    create.assert_not_called()
    (report,) = _reports(client)
    assert report["error_category"] == "input"
    assert storage.requested == []


def test_inline_dataset_launches_without_downloading(tmp_path):
    manager = _manager(tmp_path)
    client = _client()
    job = {
        "id": 9,
        "attempt": 1,
        "state": "claimed",
        "dataset": {"rows": [{"messages": []}], "validation_rows": []},
    }
    storage = Storage({})
    create = _sync(manager, client, job, storage)
    create.assert_called_once()
    paths = manager._attempt_paths(4, job)
    assert json.loads((paths.inputs / "job.json").read_text()) == job
    assert storage.requested == [] and manager._downloads == {}


def test_launched_attempt_without_workload_is_reported_as_lost(tmp_path):
    manager = _manager(tmp_path)
    client = _client()
    job = _job({"train": _split("train", TRAIN)})
    paths = manager._attempt_paths(4, job)
    paths.inputs.mkdir(parents=True)
    (paths.inputs / "job.json").write_text("{}")
    _sync(manager, client, job, Storage({"train": TRAIN}))
    (report,) = _reports(client)
    assert "disappeared" in report["error"]


def test_inactive_attempt_cancels_its_download(tmp_path):
    manager = _manager(tmp_path)
    job = _job({"train": _split("train", TRAIN)})
    name = manager._attempt_paths(4, job).name
    download = post_training_manager._DatasetDownload()
    manager._downloads[name] = download
    with patch(f"{MODULE}.list_workloads", return_value=[]):
        manager._remove_inactive(4, [])
    assert download.cancel.is_set() and manager._downloads == {}
