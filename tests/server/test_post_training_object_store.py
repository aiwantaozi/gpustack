"""S3-compatible dataset storage: configuration, signing and secret hygiene."""

import argparse
import logging
from urllib.parse import parse_qs, urlparse

import pytest
from botocore.stub import Stubber

from gpustack.cmd.start import load_config_from_yaml, set_server_options
from gpustack.cmd.start import setup_start_cmd
from gpustack.config.config import Config, get_global_config, set_global_config
from gpustack.routes import post_training_datasets
from gpustack.server import object_store
from gpustack.server.object_store import (
    InMemoryObjectStore,
    ObjectStoreError,
    S3ObjectStore,
    check_object_store,
    get_object_store,
    set_object_store,
)

_SECRET = "s3cr3t-never-shown-0123456789"
_FLAGS = {
    "--post-training-s3-endpoint": "http://127.0.0.1:9",
    "--post-training-s3-bucket": "datasets",
    "--post-training-s3-region": "eu-west-1",
    "--post-training-s3-access-key": "AKIAEXAMPLE",
    "--post-training-s3-secret-key": _SECRET,
    "--post-training-s3-prefix": "team/post-training",
    "--post-training-s3-addressing-style": "virtual",
    "--post-training-s3-presign-expires-seconds": "900",
    "--post-training-dataset-max-bytes": "2048",
    "--post-training-output-max-bytes": "4096",
}
_EXPECTED = {
    "post_training_s3_endpoint": "http://127.0.0.1:9",
    "post_training_s3_bucket": "datasets",
    "post_training_s3_region": "eu-west-1",
    "post_training_s3_access_key": "AKIAEXAMPLE",
    "post_training_s3_prefix": "team/post-training",
    "post_training_s3_addressing_style": "virtual",
    "post_training_s3_presign_expires_seconds": 900,
    "post_training_dataset_max_bytes": 2048,
    "post_training_output_max_bytes": 4096,
}


def _parse(values):
    parser = argparse.ArgumentParser()
    setup_start_cmd(parser.add_subparsers(dest="command"))
    return parser.parse_args(["start", *values])


def _clear_env(monkeypatch):
    for flag in (*_FLAGS, "--post-training-s3-verify-tls"):
        name = "GPUSTACK_" + flag.removeprefix("--").replace("-", "_").upper()
        monkeypatch.delenv(name, raising=False)


def _assert_settings(config: Config, verify_tls: bool) -> None:
    for name, value in _EXPECTED.items():
        assert getattr(config, name) == value, name
    assert config.post_training_s3_secret_key.get_secret_value() == _SECRET
    assert config.post_training_s3_verify_tls is verify_tls


def _config(tmp_path, **values) -> Config:
    settings = {
        "post_training_s3_endpoint": "http://127.0.0.1:9",
        "post_training_s3_bucket": "datasets",
        "post_training_s3_access_key": "AKIAEXAMPLE",
        "post_training_s3_secret_key": _SECRET,
        **values,
    }
    return Config(data_dir=str(tmp_path), **settings)


@pytest.fixture
def no_store_override():
    set_object_store(None)
    yield
    set_object_store(None)


@pytest.fixture
def restore_global_config():
    previous = get_global_config()
    yield
    set_global_config(previous)


@pytest.mark.parametrize(
    "verify_flag, verify_tls",
    [
        (["--post-training-s3-verify-tls"], True),
        (["--post-training-s3-verify-tls", "false"], False),
        (["--post-training-s3-verify-tls=true"], True),
    ],
)
def test_flags_reach_the_settings(monkeypatch, tmp_path, verify_flag, verify_tls):
    _clear_env(monkeypatch)
    values = [item for pair in _FLAGS.items() for item in pair]
    data = {}
    set_server_options(_parse([*values, *verify_flag]), data)
    _assert_settings(Config(data_dir=str(tmp_path), **data), verify_tls=verify_tls)


def test_environment_reaches_the_settings(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    for flag, value in _FLAGS.items():
        name = "GPUSTACK_" + flag.removeprefix("--").replace("-", "_").upper()
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_S3_VERIFY_TLS", "false")
    data = {}
    set_server_options(_parse([]), data)
    _assert_settings(Config(data_dir=str(tmp_path), **data), verify_tls=False)


def test_config_file_reaches_the_settings_and_unset_flags_keep_it(
    monkeypatch, tmp_path
):
    _clear_env(monkeypatch)
    path = tmp_path / "config.yaml"
    lines = [f"{name}: {value}" for name, value in _EXPECTED.items()]
    lines.append(f"post_training_s3_secret_key: {_SECRET}")
    path.write_text("\n".join(lines) + "\n")
    data = load_config_from_yaml(str(path))
    set_server_options(_parse([]), data)
    _assert_settings(Config(data_dir=str(tmp_path), **data), verify_tls=True)


def test_defaults_leave_object_storage_disabled(tmp_path):
    config = Config(data_dir=str(tmp_path))
    assert config.post_training_s3_endpoint is None
    assert config.post_training_s3_region == "us-east-1"
    assert config.post_training_s3_prefix == "gpustack/post-training"
    assert config.post_training_s3_addressing_style == "path"
    assert config.post_training_s3_verify_tls is True
    assert config.post_training_s3_presign_expires_seconds == 3600
    assert config.post_training_dataset_max_bytes == 1024**3
    assert config.post_training_output_max_bytes == 512 * 1024**3


def test_endpoint_requires_a_bucket(tmp_path):
    with pytest.raises(Exception) as error:
        Config(
            data_dir=str(tmp_path),
            post_training_s3_endpoint="http://127.0.0.1:9",
            post_training_s3_secret_key=_SECRET,
        )
    assert "post_training_s3_bucket" in str(error.value)
    assert _SECRET not in str(error.value)


def test_secret_is_masked_in_config_output(tmp_path):
    config = _config(tmp_path)
    for text in (repr(config), str(config), config.model_dump_json()):
        assert _SECRET not in text
    assert _SECRET not in repr(config.model_dump())


def test_presigned_url_uses_sigv4_path_style_without_the_secret(tmp_path):
    store = S3ObjectStore(_config(tmp_path))
    key = "gpustack/post-training/datasets/3/abc.jsonl"
    url = store.presign_get(key, 900)
    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    assert parsed.netloc == "127.0.0.1:9"
    assert parsed.path == f"/datasets/{key}"
    assert query["X-Amz-Algorithm"] == ["AWS4-HMAC-SHA256"]
    assert query["X-Amz-Expires"] == ["900"]
    assert query["X-Amz-Credential"][0].startswith("AKIAEXAMPLE/")
    assert _SECRET not in url


def test_virtual_addressing_puts_the_bucket_in_the_host(tmp_path):
    store = S3ObjectStore(
        _config(
            tmp_path,
            post_training_s3_endpoint="https://objects.example.test",
            post_training_s3_addressing_style="virtual",
        )
    )
    parsed = urlparse(store.presign_get("gpustack/post-training/k.jsonl", 60))
    assert parsed.netloc == "datasets.objects.example.test"
    assert parsed.path == "/gpustack/post-training/k.jsonl"


@pytest.mark.asyncio
async def test_head_and_delete_handle_missing_objects(tmp_path):
    store = S3ObjectStore(_config(tmp_path))
    key = "gpustack/post-training/datasets/1/a.jsonl"
    with Stubber(store._client) as stub:
        stub.add_client_error(
            "head_object",
            service_error_code="404",
            http_status_code=404,
            expected_params={"Bucket": "datasets", "Key": key},
        )
        stub.add_response(
            "head_object",
            {"ContentLength": 42},
            expected_params={"Bucket": "datasets", "Key": key},
        )
        stub.add_response(
            "delete_object", {}, expected_params={"Bucket": "datasets", "Key": key}
        )
        stub.add_response(
            "delete_object", {}, expected_params={"Bucket": "datasets", "Key": key}
        )
        assert await store.head(key) is None
        assert await store.head(key) == 42
        await store.delete(key)
        await store.delete(key)
        stub.assert_no_pending_responses()


@pytest.mark.asyncio
async def test_client_errors_surface_without_the_secret(tmp_path):
    store = S3ObjectStore(_config(tmp_path))
    with Stubber(store._client) as stub:
        stub.add_client_error(
            "head_object",
            service_error_code="AccessDenied",
            service_message=f"signature for {_SECRET} rejected",
            http_status_code=403,
        )
        with pytest.raises(ObjectStoreError) as error:
            await store.head("gpustack/post-training/x.jsonl")
    assert "AccessDenied" in str(error.value)
    assert _SECRET not in str(error.value)
    assert error.value.__cause__ is None


@pytest.mark.asyncio
async def test_unreachable_bucket_only_warns_without_the_secret(
    tmp_path, caplog, monkeypatch, no_store_override
):
    store = S3ObjectStore(_config(tmp_path))

    async def unreachable():
        raise ObjectStoreError(
            "Object storage could not reach the bucket the object (EndpointError)"
        )

    monkeypatch.setattr(store, "check_bucket", unreachable)
    set_object_store(store)
    with caplog.at_level(logging.WARNING, logger=object_store.__name__):
        await check_object_store()
    assert "unavailable" in caplog.text
    assert _SECRET not in caplog.text


@pytest.mark.asyncio
async def test_bucket_check_failure_from_the_client_does_not_log_the_secret(
    tmp_path, caplog, no_store_override
):
    store = S3ObjectStore(_config(tmp_path))
    set_object_store(store)
    with Stubber(store._client) as stub:
        stub.add_client_error(
            "head_bucket",
            service_error_code="InvalidAccessKeyId",
            service_message=f"bad key {_SECRET}",
            http_status_code=403,
        )
        with caplog.at_level(logging.WARNING, logger=object_store.__name__):
            await check_object_store()
    assert "InvalidAccessKeyId" in caplog.text
    assert _SECRET not in caplog.text


def test_store_is_disabled_without_an_endpoint(
    tmp_path, no_store_override, restore_global_config
):
    set_global_config(Config(data_dir=str(tmp_path)))
    assert get_object_store() is None
    memory = InMemoryObjectStore()
    set_object_store(memory)
    assert get_object_store() is memory
    set_object_store(None)
    assert get_object_store() is None


def test_configured_endpoint_builds_an_s3_store(
    tmp_path, no_store_override, restore_global_config
):
    set_global_config(_config(tmp_path))
    store = get_object_store()
    assert isinstance(store, S3ObjectStore)
    assert store.bucket == "datasets"
    assert get_object_store() is store


@pytest.mark.asyncio
async def test_storage_endpoint_reports_only_backend_and_limit(
    tmp_path, no_store_override, restore_global_config
):
    set_global_config(Config(data_dir=str(tmp_path)))
    inline = await post_training_datasets.get_training_storage()
    assert inline.model_dump() == {"backend": "inline", "max_bytes": 1024**2}

    set_global_config(_config(tmp_path, post_training_dataset_max_bytes=4096))
    set_object_store(InMemoryObjectStore())
    stored = await post_training_datasets.get_training_storage()
    assert stored.model_dump() == {"backend": "s3", "max_bytes": 4096}
    text = stored.model_dump_json()
    for secret in (_SECRET, "AKIAEXAMPLE", "127.0.0.1", "datasets"):
        assert secret not in text


def test_upload_urls_are_signed_for_put_and_parts_without_the_secret(tmp_path):
    store = S3ObjectStore(_config(tmp_path))
    key = "gpustack/post-training/jobs/1/outputs/2/artifact.zip"
    put = urlparse(store.presign_put(key, 21600))
    part = urlparse(store.presign_part(key, "upload-1", 3, 21600))
    download = urlparse(store.presign_get(key, 60, filename="training-1-1.zip"))
    assert put.path == part.path == f"/datasets/{key}"
    assert parse_qs(put.query)["X-Amz-Expires"] == ["21600"]
    assert parse_qs(part.query)["uploadId"] == ["upload-1"]
    assert parse_qs(part.query)["partNumber"] == ["3"]
    assert parse_qs(download.query)["response-content-disposition"] == [
        'attachment; filename="training-1-1.zip"'
    ]
    for url in (put, part, download):
        assert _SECRET not in url.geturl()


@pytest.mark.asyncio
async def test_multipart_uploads_complete_in_part_order_and_abort_idempotently(
    tmp_path,
):
    store = S3ObjectStore(_config(tmp_path))
    key = "gpustack/post-training/jobs/1/outputs/2/model.safetensors"
    target = {"Bucket": "datasets", "Key": key}
    with Stubber(store._client) as stub:
        stub.add_response(
            "create_multipart_upload",
            {"UploadId": "upload-1"},
            expected_params=target,
        )
        stub.add_response(
            "complete_multipart_upload",
            {},
            expected_params={
                **target,
                "UploadId": "upload-1",
                "MultipartUpload": {
                    "Parts": [
                        {"ETag": '"a"', "PartNumber": 1},
                        {"ETag": '"b"', "PartNumber": 2},
                    ]
                },
            },
        )
        stub.add_response(
            "abort_multipart_upload",
            {},
            expected_params={**target, "UploadId": "upload-2"},
        )
        stub.add_client_error(
            "abort_multipart_upload",
            service_error_code="NoSuchUpload",
            http_status_code=404,
            expected_params={**target, "UploadId": "upload-2"},
        )
        stub.add_client_error(
            "abort_multipart_upload",
            service_error_code="AccessDenied",
            http_status_code=403,
        )
        assert await store.create_multipart(key) == "upload-1"
        await store.complete_multipart(key, "upload-1", ['"a"', '"b"'])
        await store.abort_multipart(key, "upload-2")
        await store.abort_multipart(key, "upload-2")
        with pytest.raises(ObjectStoreError) as error:
            await store.abort_multipart(key, "upload-3")
        stub.assert_no_pending_responses()
    assert "AccessDenied" in str(error.value)


@pytest.mark.asyncio
async def test_in_memory_multipart_mirrors_s3_part_rules():
    store = InMemoryObjectStore()
    upload_id = await store.create_multipart("k")
    second = store.upload_part(upload_id, 2, b"cd")
    first = store.upload_part(upload_id, 1, b"ab")
    with pytest.raises(ObjectStoreError):
        await store.complete_multipart("k", upload_id, [second, first])
    await store.complete_multipart("k", upload_id, [first, second])
    assert store.objects["k"][0] == b"abcd" and store.multipart == {}
    with pytest.raises(ObjectStoreError):
        await store.complete_multipart("k", upload_id, [first, second])
    await store.abort_multipart("k", upload_id)
