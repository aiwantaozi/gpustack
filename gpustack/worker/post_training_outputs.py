"""Move post-training checkpoints and artifacts to and from object storage.

The server registers every stored output with a per-file manifest and hands
out presigned URLs for its files. Those URLs are credentials: nothing here
logs them, writes them to disk or puts them in an exception message.
"""

import errno
import hashlib
import json
import logging
import math
import os
import re
import shutil
from pathlib import Path, PurePosixPath
from typing import Callable, Dict, List, Optional
from zipfile import ZIP_STORED, ZipFile

import httpx

logger = logging.getLogger(__name__)

CHUNK_BYTES = 1024 * 1024
SHA256 = re.compile(r"^[a-f0-9]{64}$")
CHECKPOINT_NAME = re.compile(r"^checkpoints/checkpoint-([1-9][0-9]*)$")
INPUT_MANIFEST = "input-manifest.json"
ARTIFACT_FILE = "artifact.zip"
ARTIFACT_FILES = ("adapter_model.safetensors", "adapter_config.json")
# Errors where a hard link cannot be made but a copy can.
_LINK_FALLBACK_ERRNOS = frozenset(
    {errno.EXDEV, errno.EPERM, errno.EMLINK, errno.ENOTSUP, errno.EOPNOTSUPP}
)


class DownloadCancelled(Exception):
    """The attempt ended while its inputs were downloading."""


class UploadCancelled(Exception):
    """The attempt ended while one of its outputs was uploading."""


class OutputSealed(Exception):
    """The server no longer accepts outputs for this attempt."""


class CheckpointChecksumError(ValueError):
    """A downloaded checkpoint does not match its stored manifest."""


class OutputSnapshotError(ValueError):
    """A local checkpoint cannot be captured for upload."""


def checkpoint_step(name) -> Optional[int]:
    """Return the step of a ``checkpoints/checkpoint-<step>`` output name."""
    match = CHECKPOINT_NAME.match(name) if isinstance(name, str) else None
    return int(match.group(1)) if match else None


def checkpoint_committed(path: Path, step: int) -> bool:
    """Whether the runner committed this checkpoint after every rank saved it.

    The runner writes ``.complete`` only after verifying the files that the
    attempt's backend needs (per-rank RNG state for DDP, ``global_step*``
    shards for ZeRO), so the marker, not a fixed file list, decides.
    """
    marker = path / ".complete"
    if marker.is_symlink() or not marker.is_file():
        return False
    try:
        committed = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(committed, dict)
        and committed.get("step") == step
        and (path / "trainer_state.json").is_file()
    )


def _relative(value) -> Optional[PurePosixPath]:
    """A normalized relative POSIX path, or None for anything else."""
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        return None
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        return None
    if path.as_posix() != value:
        return None
    return path


def contained(root: Path, value: str) -> Path:
    """Resolve ``value`` below ``root``, refusing any path that leaves it."""
    relative = _relative(value)
    if relative is None:
        raise ValueError("An output path is not a plain relative path")
    path = root.joinpath(*relative.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("An output path escaped its directory")
    return path


def checkpoint_source(job) -> Optional[dict]:
    """Return the claim's stored checkpoint to restore, or None.

    Raises:
        ValueError: The source does not describe the job's recorded checkpoint.
    """
    source = job.get("checkpoint_source")
    if source is None or job.get("output_storage") != "s3":
        return None
    if not isinstance(source, dict):
        raise ValueError("The stored checkpoint is malformed.")
    name = source.get("name")
    step = checkpoint_step(name)
    files = source.get("files")
    if (
        step is None
        or name != job.get("checkpoint")
        or not isinstance(files, list)
        or not files
    ):
        raise ValueError("The stored checkpoint is malformed.")
    seen = set()
    for item in files:
        if not isinstance(item, dict):
            raise ValueError("The stored checkpoint is malformed.")
        path, url = item.get("path"), item.get("url")
        size, digest = item.get("size_bytes"), item.get("sha256")
        if (
            _relative(path) is None
            or path in seen
            or not (path == INPUT_MANIFEST or path.startswith(f"{name}/"))
            or not isinstance(url, str)
            or not url.startswith(("https://", "http://"))
            or type(size) is not int
            or size < 0
            or not isinstance(digest, str)
            or SHA256.match(digest) is None
        ):
            raise ValueError("The stored checkpoint is malformed.")
        seen.add(path)
    if f"{name}/.complete" not in seen or f"{name}/trainer_state.json" not in seen:
        raise ValueError("The stored checkpoint is malformed.")
    return source


def checkpoint_reusable(output: Path, source: dict) -> bool:
    """Whether ``output`` already holds the stored checkpoint.

    The checkpoint must be committed and every stored file present with its
    recorded size. ``input-manifest.json`` only has to exist: the runner
    rewrites it at every launch, and a restore never replaces it.
    """
    name, step = source["name"], checkpoint_step(source["name"])
    try:
        directory = contained(output, name)
        if directory.is_symlink() or not checkpoint_committed(directory, step):
            return False
        for item in source["files"]:
            local = contained(output, item["path"])
            if item["path"] == INPUT_MANIFEST:
                if local.is_symlink() or not local.is_file():
                    return False
                continue
            if (
                local.is_symlink()
                or not local.is_file()
                or local.stat().st_size != item["size_bytes"]
            ):
                return False
    except (OSError, ValueError):
        return False
    return True


def file_sha256(path: Path, cancel=None) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_BYTES), b""):
            if cancel is not None and cancel.is_set():
                raise UploadCancelled()
            hasher.update(chunk)
    return hasher.hexdigest()


def file_matches(path: Path, size: int, digest: str) -> bool:
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        return False
    return file_sha256(path) == digest


def download_verified(
    http,
    url: str,
    target: Path,
    size: int,
    digest: str,
    cancel,
    mismatch: Callable[[bool], Exception],
) -> bool:
    """Stream ``url`` to ``target``, bounded by and verified against the metadata.

    Args:
        mismatch: Builds the error for content that is larger than ``size``
            (True) or does not match the checksum (False).

    Returns:
        False when a verified copy already existed, True after a download.

    Raises:
        DownloadCancelled: ``cancel`` was set meanwhile.
    """
    if cancel.is_set():
        raise DownloadCancelled()
    if file_matches(target, size, digest):
        return False
    partial = target.parent / f".{target.name}.part"
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    hasher, received = hashlib.sha256(), 0
    try:
        with (
            os.fdopen(os.open(partial, flags, 0o600), "wb") as stream,
            http.stream("GET", url) as response,
        ):
            response.raise_for_status()
            for chunk in response.iter_bytes(CHUNK_BYTES):
                if cancel.is_set():
                    raise DownloadCancelled()
                received += len(chunk)
                if received > size:
                    raise mismatch(True)
                hasher.update(chunk)
                stream.write(chunk)
        if received != size or hasher.hexdigest() != digest:
            raise mismatch(False)
        if cancel.is_set():
            raise DownloadCancelled()
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return True


def transfer_reason(exc: Exception) -> str:
    """Describe a transfer failure without the URL that httpx messages carry."""
    response = getattr(exc, "response", None)
    if isinstance(exc, httpx.HTTPStatusError) and response is not None:
        return f"HTTP {response.status_code}"
    if isinstance(exc, OSError) and exc.strerror:
        return exc.strerror
    return type(exc).__name__


def _checksum_error(_larger: bool) -> Exception:
    return CheckpointChecksumError("The stored checkpoint failed its checksum.")


def restore_checkpoint(http, source: dict, output: Path, staging: Path, cancel) -> None:
    """Download a stored checkpoint and move it into the job's output.

    Files land in ``staging`` first; verified files there are reused by a
    later try. ``input-manifest.json`` is written only when the output has
    none, because the runner's own copy records the revisions it resolved.

    Raises:
        CheckpointChecksumError: A file or the checkpoint does not match.
        DownloadCancelled: ``cancel`` was set meanwhile.
    """
    name, step = source["name"], checkpoint_step(source["name"])
    staging.mkdir(parents=True, exist_ok=True, mode=0o700)
    for item in source["files"]:
        if cancel.is_set():
            raise DownloadCancelled()
        target = contained(staging, item["path"])
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        download_verified(
            http,
            item["url"],
            target,
            item["size_bytes"],
            item["sha256"],
            cancel,
            _checksum_error,
        )
    restored = contained(staging, name)
    if not checkpoint_committed(restored, step):
        raise CheckpointChecksumError("The stored checkpoint failed its checksum.")
    if cancel.is_set():
        raise DownloadCancelled()
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    destination = contained(output, name)
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if destination.is_symlink() or destination.is_file():
        destination.unlink()
    elif destination.exists():
        shutil.rmtree(destination)
    os.replace(restored, destination)
    manifest = output / INPUT_MANIFEST
    staged = staging / INPUT_MANIFEST
    if staged.is_file() and not manifest.is_symlink() and not manifest.exists():
        os.replace(staged, manifest)
    shutil.rmtree(staging, ignore_errors=True)


def _link_or_copy(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError as exc:
        if exc.errno not in _LINK_FALLBACK_ERRNOS:
            raise
        shutil.copy2(source, target, follow_symlinks=False)


def snapshot_checkpoint(output: Path, name: str, target: Path) -> None:
    """Capture ``output/<name>`` and the input manifest under ``target``.

    Hard links keep the files the runner wrote even if it rotates the
    checkpoint away during the upload; a copy is the fallback where links are
    not possible.

    Raises:
        OutputSnapshotError: The checkpoint holds a symlink or special file.
        OSError: The checkpoint vanished while it was captured.
    """
    source = contained(output, name)
    if source.is_symlink() or not source.is_dir():
        raise OutputSnapshotError("The checkpoint is not a directory")
    destination = target.joinpath(*PurePosixPath(name).parts)
    destination.mkdir(parents=True, mode=0o700)
    for directory, subdirectories, files in os.walk(source):
        here = Path(directory)
        relative = here.relative_to(source)
        for entry in subdirectories:
            if (here / entry).is_symlink():
                raise OutputSnapshotError("The checkpoint contains a symlink")
            (destination / relative / entry).mkdir(mode=0o700)
        for entry in files:
            item = here / entry
            if item.is_symlink() or not item.is_file():
                raise OutputSnapshotError("The checkpoint contains a special file")
            _link_or_copy(item, destination / relative / entry)
    manifest = output / INPUT_MANIFEST
    if manifest.is_symlink():
        raise OutputSnapshotError("The input manifest is a symlink")
    if manifest.is_file():
        _link_or_copy(manifest, target / INPUT_MANIFEST)


def manifest_files(root: Path, cancel=None) -> List[Dict]:
    """Return ``[{path, size_bytes, sha256}]`` of every file below ``root``."""
    files = []
    for directory, _, names in os.walk(root):
        for entry in names:
            item = Path(directory) / entry
            if item.is_symlink() or not item.is_file():
                raise OutputSnapshotError("The output contains a special file")
            files.append(
                {
                    "path": item.relative_to(root).as_posix(),
                    "size_bytes": item.stat().st_size,
                    "sha256": file_sha256(item, cancel),
                }
            )
    return sorted(files, key=lambda item: item["path"])


def write_artifact_zip(stream, directory: Path) -> None:
    """Write the deployable adapter files of ``directory`` as a stored ZIP."""
    with ZipFile(stream, "w", compression=ZIP_STORED) as bundle:
        for name in ARTIFACT_FILES:
            item = directory / name
            if item.is_symlink():
                raise ValueError("Training artifact files must be regular files")
            bundle.write(item, arcname=name)


def _chunks(path: Path, offset: int, length: int, cancel):
    with path.open("rb") as stream:
        stream.seek(offset)
        remaining = length
        while remaining > 0:
            if cancel.is_set():
                raise UploadCancelled()
            chunk = stream.read(min(CHUNK_BYTES, remaining))
            if not chunk:
                raise OSError(errno.EIO, "The output file shrank during upload")
            remaining -= len(chunk)
            yield chunk


def _put(http, url: str, path: Path, offset: int, length: int, cancel) -> str:
    if cancel.is_set():
        raise UploadCancelled()
    response = http.put(
        url,
        content=_chunks(path, offset, length, cancel),
        headers={"Content-Length": str(length)},
    )
    response.raise_for_status()
    return response.headers.get("ETag") or ""


def _post(client, path: str, body: dict) -> dict:
    response = client.post(path, json=body)
    if response.status_code == 409:
        raise OutputSealed()
    response.raise_for_status()
    return response.json()


def upload_output(
    client,
    http,
    attempt: dict,
    kind: str,
    name: str,
    step: Optional[int],
    root: Path,
    files: List[Dict],
    cancel,
) -> dict:
    """Register, upload and complete one output.

    Args:
        client: The server API client.
        http: A plain client for the presigned object-store URLs; it must not
            carry the server's credentials.
        attempt: ``{worker_id, job_id, attempt}`` of the uploading attempt.
        root: The directory that ``files`` paths are relative to.

    Returns:
        The completed output as the server describes it.

    Raises:
        OutputSealed: The server refused the output (HTTP 409).
        UploadCancelled: ``cancel`` was set meanwhile.
    """
    if cancel.is_set():
        raise UploadCancelled()
    sizes = {item["path"]: item["size_bytes"] for item in files}
    plan = _post(
        client,
        "/post-training/worker/outputs",
        {**attempt, "kind": kind, "name": name, "step": step, "files": files},
    )
    uploads = plan["uploads"]
    if sorted(item["path"] for item in uploads) != sorted(sizes):
        raise ValueError("The output upload plan does not match the manifest")
    parts = []
    for upload in uploads:
        path = upload["path"]
        local, size = contained(root, path), sizes[path]
        if upload["method"] == "PUT":
            _put(http, upload["url"], local, 0, size, cancel)
            continue
        if upload["method"] != "MULTIPART":
            raise ValueError("The output upload plan names an unknown method")
        part_size = int(upload["part_size"])
        numbered = sorted(upload["parts"], key=lambda part: part["number"])
        if part_size <= 0 or [part["number"] for part in numbered] != list(
            range(1, max(1, math.ceil(size / part_size)) + 1)
        ):
            raise ValueError("The output upload plan does not match the file")
        etags = []
        for part in numbered:
            offset = (part["number"] - 1) * part_size
            etag = _put(
                http,
                part["url"],
                local,
                offset,
                min(part_size, size - offset),
                cancel,
            )
            if not etag:
                raise ValueError("The object store returned no part ETag")
            etags.append(etag)
        parts.append({"path": path, "etags": etags})
    if cancel.is_set():
        raise UploadCancelled()
    return _post(
        client,
        f"/post-training/worker/outputs/{plan['id']}/complete",
        {**attempt, "parts": parts},
    )
