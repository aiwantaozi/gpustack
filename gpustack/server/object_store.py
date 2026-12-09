"""S3-compatible object storage used by post-training datasets.

GPUStack does not run an object store itself; it connects to one configured by
the administrator. Every key the server writes lives under the configured
prefix. The secret key is only ever handed to the boto3 client and never
appears in logs, responses or error messages.
"""

import asyncio
import logging
import threading
from pathlib import Path
from typing import AsyncIterator, Dict, Optional, Protocol, Tuple

from gpustack.config.config import Config, get_global_config

logger = logging.getLogger(__name__)

STREAM_CHUNK_BYTES = 1024 * 1024
_NOT_FOUND_CODES = {"404", "NoSuchKey", "NotFound", "NoSuchBucket"}


class ObjectStoreError(Exception):
    """An object store request failed; the message never includes credentials."""


class ObjectStore(Protocol):
    prefix: str

    async def put_file(
        self, key: str, path: Path, *, content_type: str = "application/x-ndjson"
    ) -> None: ...

    def open_stream(self, key: str) -> AsyncIterator[bytes]: ...

    async def head(self, key: str) -> Optional[int]: ...

    async def delete(self, key: str) -> None: ...

    def presign_get(self, key: str, expires_seconds: int) -> str: ...


def _error_code(error: Exception) -> str:
    response = getattr(error, "response", None) or {}
    return str((response.get("Error") or {}).get("Code") or "")


class S3ObjectStore:
    """Run boto3's blocking S3 calls in worker threads."""

    def __init__(self, config: Config):
        import boto3
        from botocore.config import Config as BotoConfig

        secret = config.post_training_s3_secret_key
        self.prefix = config.post_training_s3_prefix.strip("/")
        self.bucket = config.post_training_s3_bucket
        self._client = boto3.session.Session().client(
            "s3",
            endpoint_url=config.post_training_s3_endpoint,
            region_name=config.post_training_s3_region,
            aws_access_key_id=config.post_training_s3_access_key,
            aws_secret_access_key=secret.get_secret_value() if secret else None,
            verify=config.post_training_s3_verify_tls,
            config=BotoConfig(
                signature_version="s3v4",
                s3={"addressing_style": config.post_training_s3_addressing_style},
                retries={"max_attempts": 3, "mode": "standard"},
                connect_timeout=10,
                read_timeout=60,
            ),
        )

    async def put_file(
        self, key: str, path: Path, *, content_type: str = "application/x-ndjson"
    ) -> None:
        def upload():
            self._client.upload_file(
                str(path),
                self.bucket,
                key,
                ExtraArgs={"ContentType": content_type},
            )

        await self._call(upload, "upload")

    async def open_stream(self, key: str) -> AsyncIterator[bytes]:
        response = await self._call(
            lambda: self._client.get_object(Bucket=self.bucket, Key=key), "read"
        )
        body = response["Body"]
        try:
            while True:
                chunk = await self._call(lambda: body.read(STREAM_CHUNK_BYTES), "read")
                if not chunk:
                    return
                yield chunk
        finally:
            await asyncio.to_thread(body.close)

    async def head(self, key: str) -> Optional[int]:
        from botocore.exceptions import ClientError

        def head_object():
            try:
                return self._client.head_object(Bucket=self.bucket, Key=key)
            except ClientError as error:
                if _error_code(error) in _NOT_FOUND_CODES:
                    return None
                raise

        response = await self._call(head_object, "inspect")
        return None if response is None else int(response["ContentLength"])

    async def delete(self, key: str) -> None:
        # S3 DeleteObject already succeeds for a missing key.
        await self._call(
            lambda: self._client.delete_object(Bucket=self.bucket, Key=key),
            "delete",
        )

    def presign_get(self, key: str, expires_seconds: int) -> str:
        return self._client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=expires_seconds,
        )

    async def check_bucket(self) -> None:
        await self._call(
            lambda: self._client.head_bucket(Bucket=self.bucket), "reach the bucket"
        )

    @staticmethod
    async def _call(function, action: str):
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            return await asyncio.to_thread(function)
        except ClientError as error:
            code = _error_code(error) or "unknown"
            raise ObjectStoreError(
                f"Object storage could not {action} the object ({code})"
            ) from None
        except BotoCoreError as error:
            raise ObjectStoreError(
                f"Object storage could not {action} the object "
                f"({type(error).__name__})"
            ) from None


class InMemoryObjectStore:
    """Dictionary-backed store for tests; presigned URLs are fake but stable."""

    def __init__(self, prefix: str = "gpustack/post-training"):
        self.prefix = prefix.strip("/")
        self.objects: Dict[str, Tuple[bytes, str]] = {}
        self.puts = 0

    async def put_file(
        self, key: str, path: Path, *, content_type: str = "application/x-ndjson"
    ) -> None:
        self.objects[key] = (await asyncio.to_thread(path.read_bytes), content_type)
        self.puts += 1

    async def open_stream(self, key: str) -> AsyncIterator[bytes]:
        if key not in self.objects:
            raise ObjectStoreError("Object storage could not read the object (404)")
        data = self.objects[key][0]
        for start in range(0, len(data), 7):
            yield data[start : start + 7]

    async def head(self, key: str) -> Optional[int]:
        item = self.objects.get(key)
        return None if item is None else len(item[0])

    async def delete(self, key: str) -> None:
        self.objects.pop(key, None)

    def presign_get(self, key: str, expires_seconds: int) -> str:
        return f"https://objects.invalid/{key}?X-Amz-Expires={expires_seconds}"


_store_lock = threading.Lock()
_store: Optional[ObjectStore] = None
_store_config: Optional[int] = None
_override: Optional[ObjectStore] = None


def set_object_store(store: Optional[ObjectStore]) -> None:
    """Replace the configured store, e.g. with ``InMemoryObjectStore`` in tests."""
    global _override
    _override = store


def get_object_store() -> Optional[ObjectStore]:
    """Return the configured object store, or ``None`` when S3 is not configured."""
    global _store, _store_config
    if _override is not None:
        return _override
    try:
        config = get_global_config()
    except Exception:
        return None
    if config is None or not config.post_training_s3_endpoint:
        return None
    with _store_lock:
        if _store is None or _store_config != id(config):
            _store = S3ObjectStore(config)
            _store_config = id(config)
        return _store


async def check_object_store() -> None:
    """Warn, without failing startup, when the configured bucket is unreachable."""
    store = get_object_store()
    if not isinstance(store, S3ObjectStore):
        return
    try:
        await store.check_bucket()
    except ObjectStoreError as error:
        logger.warning(
            "Post-training dataset storage is unavailable: %s. Dataset uploads "
            "fail until the bucket is reachable.",
            error,
        )
    except Exception as error:  # noqa: BLE001 - startup must continue
        logger.warning(
            "Post-training dataset storage check failed: %s", type(error).__name__
        )
