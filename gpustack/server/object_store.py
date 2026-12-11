"""S3-compatible object storage used by post-training datasets and outputs.

GPUStack does not run an object store itself; it connects to one configured by
the administrator. Every key the server writes lives under the configured
prefix. The secret key is only ever handed to the boto3 client and never
appears in logs, responses or error messages.
"""

import asyncio
import hashlib
import logging
import threading
import uuid
from pathlib import Path
from typing import AsyncIterator, Dict, List, Optional, Protocol, Tuple
from urllib.parse import quote

from gpustack.config.config import Config, get_global_config

logger = logging.getLogger(__name__)

STREAM_CHUNK_BYTES = 1024 * 1024
_NOT_FOUND_CODES = {"404", "NoSuchKey", "NotFound", "NoSuchBucket"}
_MISSING_UPLOAD_CODES = {"404", "NoSuchUpload"}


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

    def presign_get(
        self, key: str, expires_seconds: int, filename: Optional[str] = None
    ) -> str: ...

    def presign_put(self, key: str, expires_seconds: int) -> str: ...

    async def create_multipart(self, key: str) -> str: ...

    def presign_part(
        self, key: str, upload_id: str, number: int, expires_seconds: int
    ) -> str: ...

    async def complete_multipart(
        self, key: str, upload_id: str, etags: List[str]
    ) -> None: ...

    async def abort_multipart(self, key: str, upload_id: str) -> None: ...


def _attachment(filename: str) -> str:
    return f'attachment; filename="{filename}"'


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

    def presign_get(
        self, key: str, expires_seconds: int, filename: Optional[str] = None
    ) -> str:
        params = {"Bucket": self.bucket, "Key": key}
        if filename is not None:
            params["ResponseContentDisposition"] = _attachment(filename)
        return self._client.generate_presigned_url(
            "get_object", Params=params, ExpiresIn=expires_seconds
        )

    def presign_put(self, key: str, expires_seconds: int) -> str:
        return self._client.generate_presigned_url(
            "put_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=expires_seconds,
        )

    async def create_multipart(self, key: str) -> str:
        response = await self._call(
            lambda: self._client.create_multipart_upload(Bucket=self.bucket, Key=key),
            "start a multipart upload of",
        )
        return response["UploadId"]

    def presign_part(
        self, key: str, upload_id: str, number: int, expires_seconds: int
    ) -> str:
        return self._client.generate_presigned_url(
            "upload_part",
            Params={
                "Bucket": self.bucket,
                "Key": key,
                "UploadId": upload_id,
                "PartNumber": number,
            },
            ExpiresIn=expires_seconds,
        )

    async def complete_multipart(
        self, key: str, upload_id: str, etags: List[str]
    ) -> None:
        parts = [
            {"ETag": etag, "PartNumber": number} for number, etag in enumerate(etags, 1)
        ]
        await self._call(
            lambda: self._client.complete_multipart_upload(
                Bucket=self.bucket,
                Key=key,
                UploadId=upload_id,
                MultipartUpload={"Parts": parts},
            ),
            "complete a multipart upload of",
        )

    async def abort_multipart(self, key: str, upload_id: str) -> None:
        from botocore.exceptions import ClientError

        def abort():
            try:
                self._client.abort_multipart_upload(
                    Bucket=self.bucket, Key=key, UploadId=upload_id
                )
            except ClientError as error:
                # An upload that was already completed or aborted is gone.
                if _error_code(error) not in _MISSING_UPLOAD_CODES:
                    raise

        await self._call(abort, "abort a multipart upload of")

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
        # upload_id -> {part number: bytes}, plus the key each upload targets.
        self.multipart: Dict[str, Dict[int, bytes]] = {}
        self.multipart_keys: Dict[str, str] = {}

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

    def presign_get(
        self, key: str, expires_seconds: int, filename: Optional[str] = None
    ) -> str:
        url = f"https://objects.invalid/{key}?X-Amz-Expires={expires_seconds}"
        if filename is not None:
            url += "&response-content-disposition=" + quote(_attachment(filename))
        return url

    def presign_put(self, key: str, expires_seconds: int) -> str:
        return f"https://objects.invalid/{key}?X-Amz-Expires={expires_seconds}&put=1"

    async def create_multipart(self, key: str) -> str:
        upload_id = uuid.uuid4().hex
        self.multipart[upload_id] = {}
        self.multipart_keys[upload_id] = key
        return upload_id

    def presign_part(
        self, key: str, upload_id: str, number: int, expires_seconds: int
    ) -> str:
        return (
            f"https://objects.invalid/{key}?X-Amz-Expires={expires_seconds}"
            f"&uploadId={upload_id}&partNumber={number}"
        )

    async def complete_multipart(
        self, key: str, upload_id: str, etags: List[str]
    ) -> None:
        parts = self.multipart.get(upload_id)
        if parts is None or self.multipart_keys.get(upload_id) != key:
            raise ObjectStoreError(
                "Object storage could not complete a multipart upload of the "
                "object (NoSuchUpload)"
            )
        expected = [_etag(parts[number]) for number in sorted(parts)]
        if sorted(parts) != list(range(1, len(parts) + 1)) or expected != etags:
            raise ObjectStoreError(
                "Object storage could not complete a multipart upload of the "
                "object (InvalidPart)"
            )
        data = b"".join(parts[number] for number in sorted(parts))
        self.objects[key] = (data, "application/octet-stream")
        del self.multipart[upload_id], self.multipart_keys[upload_id]

    async def abort_multipart(self, key: str, upload_id: str) -> None:
        self.multipart.pop(upload_id, None)
        self.multipart_keys.pop(upload_id, None)

    def put_bytes(self, key: str, data: bytes) -> None:
        """Store an object as a Worker's presigned PUT would."""
        self.objects[key] = (data, "application/octet-stream")
        self.puts += 1

    def upload_part(self, upload_id: str, number: int, data: bytes) -> str:
        """Store one part as a Worker's presigned part upload would."""
        if upload_id not in self.multipart:
            raise ObjectStoreError("Object storage has no such multipart upload")
        self.multipart[upload_id][number] = data
        return _etag(data)


def _etag(data: bytes) -> str:
    return f'"{hashlib.md5(data, usedforsecurity=False).hexdigest()}"'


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
