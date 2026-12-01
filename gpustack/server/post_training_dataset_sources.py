"""Read public, versioned text files from supported dataset Hubs."""

import asyncio
import hashlib
import json
import re
from datetime import datetime, timezone
from math import ceil
from pathlib import PurePosixPath
from typing import Optional, TypeGuard
from urllib.parse import quote

import httpx

from gpustack.api.exceptions import (
    GatewayTimeoutException,
    InvalidException,
    NotFoundException,
    ServiceUnavailableException,
)
from gpustack.schemas.post_training import DatasetSourceSort
from gpustack.server.post_training_dataset_card import catalog_configs

_HUGGINGFACE = "https://huggingface.co"
_MODELSCOPE = "https://modelscope.cn"
_MODELSCOPE_DATASETS = "https://www.modelscope.cn/api/v1/dolphin/datasets"
_HUGGINGFACE_HOSTS = frozenset({"huggingface.co"})
_MODELSCOPE_HOSTS = frozenset({"modelscope.cn", "www.modelscope.cn"})
_HUGGINGFACE_DOWNLOAD_HOSTS = _HUGGINGFACE_HOSTS | {
    "cdn-lfs.huggingface.co",
    "cdn-lfs.hf.co",
    "cdn-lfs-us-1.hf.co",
    "cdn-lfs-eu-1.hf.co",
    "cas-bridge.xethub.hf.co",
}
_MODELSCOPE_DOWNLOAD_HOSTS = _MODELSCOPE_HOSTS | {
    "cdn-lfs-cn-1.modelscope.cn",
    "cdn-lfs-cn-2.modelscope.cn",
}
_REPOSITORY = re.compile(
    r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}"
)
_REVISION = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./-]{0,127}")
_COMMIT = re.compile(r"[A-Fa-f0-9]{40}")
_EXTENSIONS = frozenset({".json", ".jsonl", ".ndjson", ".csv"})
_MAX_FILE_BYTES = 1024**2
_MAX_METADATA_BYTES = 2 * 1024**2
_MAX_README_BYTES = 128 * 1024
_MAX_TREE_ENTRIES = 1000
_TREE_PAGE_SIZE = 100
_SEARCH_RESULTS = 20
_BROWSE_RESULTS = 60
_HUGGINGFACE_SORT = {
    "trending": "trendingScore",
    "likes": "likes",
    "downloads": "downloads",
    "updated": "lastModified",
}


def _valid_repository(value: object) -> bool:
    return isinstance(value, str) and _REPOSITORY.fullmatch(value) is not None


def _revision(value: str) -> str:
    if not _REVISION.fullmatch(value) or {"", ".", ".."} & set(value.split("/")):
        raise InvalidException(message="Enter a valid dataset branch, tag, or commit")
    return value


def _valid_path(value: object) -> TypeGuard[str]:
    return (
        isinstance(value, str)
        and 0 < len(value) <= 512
        and not {"", ".", ".."} & set(value.split("/"))
        and "\\" not in value
        and "%" not in value
        and not any(
            ord(char) < 32 or ord(char) == 127 or 0xD800 <= ord(char) <= 0xDFFF
            for char in value
        )
    )


def _supported_file(value: object) -> TypeGuard[str]:
    return _valid_path(value) and PurePosixPath(value).suffix.lower() in _EXTENSIONS


def _validate_source(provider: str, repository: str) -> None:
    _validate_provider(provider)
    if not _valid_repository(repository):
        raise InvalidException(message="Enter the dataset repository as owner/name")


def _validate_provider(provider: str) -> None:
    if provider not in {"huggingface", "modelscope"}:
        raise InvalidException(message="Choose Hugging Face or ModelScope")


def _hub_failure() -> ServiceUnavailableException:
    return ServiceUnavailableException(
        message="The dataset Hub could not return the requested data"
    )


def _public_source_missing() -> NotFoundException:
    return NotFoundException(
        message="The public dataset, version or file was not found"
    )


async def _read_body(response: httpx.Response, limit: int) -> bytes:
    content_length = response.headers.get("content-length", "")
    if content_length.isdecimal() and (
        len(content_length) > 9 or int(content_length) > limit
    ):
        _raise_size_limit(limit)
    if response.headers.get("content-encoding", "identity").lower() != "identity":
        raise _hub_failure()

    body = bytearray()
    async for chunk in response.aiter_raw():
        if len(body) + len(chunk) > limit:
            _raise_size_limit(limit)
        body.extend(chunk)
    return bytes(body)


def _raise_size_limit(limit: int) -> None:
    if limit == _MAX_FILE_BYTES:
        raise InvalidException(message="Choose a dataset file no larger than 1 MiB")
    raise InvalidException(
        message="Choose a dataset repository with a smaller file list"
    )


async def _get(
    client: httpx.AsyncClient,
    url: str,
    allowed_hosts: frozenset[str],
    *,
    params: Optional[dict] = None,
    limit: int = _MAX_METADATA_BYTES,
) -> bytes:
    try:
        target = httpx.URL(url, params=params)
        async with asyncio.timeout(15):
            for _ in range(4):
                if (
                    target.scheme != "https"
                    or target.host not in allowed_hosts
                    or target.port not in (None, 443)
                    or target.userinfo
                ):
                    raise _hub_failure()
                async with client.stream(
                    "GET", target, headers={"Accept-Encoding": "identity"}
                ) as response:
                    if response.is_redirect:
                        location = response.headers.get("location")
                        if not location:
                            raise _hub_failure()
                        target = target.join(location)
                        continue
                    if response.status_code in {401, 403, 404}:
                        raise _public_source_missing()
                    if response.status_code != 200:
                        raise _hub_failure()
                    return await _read_body(response, limit)
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise GatewayTimeoutException(
            message="The dataset Hub did not respond in time"
        ) from exc
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise _hub_failure() from exc
    raise _hub_failure()


def _json(body: bytes) -> object:
    try:
        return json.loads(body)
    except (ValueError, RecursionError) as exc:
        raise _hub_failure() from exc


def _modelscope_data(body: bytes) -> object:
    data = _json(body)
    if not isinstance(data, dict):
        raise _hub_failure()
    if data.get("Code") in (401, 403, 404):
        raise _public_source_missing()
    if data.get("Code") != 200:
        raise _hub_failure()
    return data.get("Data")


async def _huggingface_info(
    client: httpx.AsyncClient,
    repository: str,
    revision: Optional[str],
    *,
    files_metadata: bool = False,
) -> dict:
    url = f"{_HUGGINGFACE}/api/datasets/{repository}"
    if revision is not None:
        url += f"/revision/{quote(revision, safe='')}"
    params = (
        {"blobs": "true"}
        if files_metadata
        else {"expand": ["sha", "siblings", "private", "gated"]}
    )
    data = _json(await _get(client, url, _HUGGINGFACE_HOSTS, params=params))
    if not isinstance(data, dict):
        raise _hub_failure()
    sha = data.get("sha")
    if not isinstance(sha, str) or not _COMMIT.fullmatch(sha):
        raise _hub_failure()
    if data.get("private") or data.get("gated"):
        raise _public_source_missing()
    return data


def _parse_modelscope_refs(body: bytes) -> dict[str, str]:
    # Smart Git ref advertisements use length-prefixed packets, not lines.
    if not body.startswith(b"001e# service=git-upload-pack\n0000") or not body.endswith(
        b"0000"
    ):
        raise _hub_failure()
    refs = {}
    offset = 34
    while offset < len(body):
        try:
            length = int(body[offset : offset + 4], 16)
        except ValueError as exc:
            raise _hub_failure() from exc
        if length == 0 and offset + 4 == len(body):
            return refs
        if length <= 4 or offset + length > len(body):
            raise _hub_failure()
        packet = body[offset + 4 : offset + length].split(b"\0", 1)[0].rstrip(b"\n")
        commit, _, name = packet.partition(b" ")
        raw_commit = commit.decode("ascii", errors="ignore")
        if _COMMIT.fullmatch(raw_commit) and raw_commit != "0" * 40:
            refs[name.decode("utf-8", errors="replace")] = raw_commit.lower()
        offset += length
    raise _hub_failure()


async def _modelscope_revision(
    client: httpx.AsyncClient, repository: str, revision: str
) -> str:
    if _COMMIT.fullmatch(revision):
        return revision.lower()
    refs = _parse_modelscope_refs(
        await _get(
            client,
            f"{_MODELSCOPE}/datasets/{repository}.git/info/refs",
            _MODELSCOPE_HOSTS,
            params={"service": "git-upload-pack"},
        )
    )
    names = (
        (f"{revision}^{{}}", revision)
        if revision.startswith("refs/tags/")
        else (
            revision,
            f"refs/heads/{revision}",
            f"refs/tags/{revision}^{{}}",
            f"refs/tags/{revision}",
        )
    )
    for name in names:
        if name in refs:
            return refs[name]
    raise _public_source_missing()


async def _modelscope_dataset_id(client: httpx.AsyncClient, repository: str) -> str:
    metadata = _modelscope_data(
        await _get(
            client,
            f"{_MODELSCOPE}/api/v1/datasets/{repository}",
            _MODELSCOPE_HOSTS,
        )
    )
    if not isinstance(metadata, dict) or metadata.get("Visibility") != 5:
        raise _public_source_missing()
    dataset_id = str(metadata.get("Id"))
    if not re.fullmatch(r"[1-9][0-9]{0,18}", dataset_id):
        raise _hub_failure()
    return dataset_id


async def _modelscope_tree_page(
    client: httpx.AsyncClient,
    dataset_id: str,
    revision: str,
    page: int,
    directory: str = "",
    *,
    recursive: bool = False,
) -> tuple[int, list[dict]]:
    data = _modelscope_data(
        await _get(
            client,
            f"{_MODELSCOPE}/api/v1/datasets/{dataset_id}/repo/tree",
            _MODELSCOPE_HOSTS,
            params={
                "Revision": revision,
                "Root": f"/{directory}",
                "Recursive": str(recursive),
                "PageNumber": page,
                "PageSize": _TREE_PAGE_SIZE,
            },
        )
    )
    if not isinstance(data, dict) or not isinstance(data.get("Files"), list):
        raise _hub_failure()
    total = _nonnegative_int(data.get("TotalCount"))
    if total is None or len(data["Files"]) > _TREE_PAGE_SIZE:
        raise _hub_failure()
    return total, [item for item in data["Files"] if isinstance(item, dict)]


def _modelscope_tree_blobs(entries: list[dict]) -> dict[str, Optional[int]]:
    return {
        item["Path"]: _nonnegative_int(item.get("Size"))
        for item in entries
        if item.get("Type") == "blob" and _valid_path(item.get("Path"))
    }


async def _modelscope_paths(
    client: httpx.AsyncClient, dataset_id: str, revision: str
) -> Optional[dict[str, Optional[int]]]:
    total, entries = await _modelscope_tree_page(
        client, dataset_id, revision, 1, recursive=True
    )
    if total > _MAX_TREE_ENTRIES:
        return None
    files = _modelscope_tree_blobs(entries)
    for page in range(2, ceil(total / _TREE_PAGE_SIZE) + 1):
        page_total, entries = await _modelscope_tree_page(
            client, dataset_id, revision, page, recursive=True
        )
        if page_total != total:
            raise _hub_failure()
        files.update(_modelscope_tree_blobs(entries))
    return files


async def _modelscope_directory(
    client: httpx.AsyncClient,
    dataset_id: str,
    revision: str,
    directory: str,
    page: int,
) -> dict:
    total, entries = await _modelscope_tree_page(
        client, dataset_id, revision, page, directory
    )
    # Tree API paths are repository-relative. This endpoint lists only direct
    # children so each page can be displayed without resolving descendants.
    children = [
        item
        for item in entries
        if _valid_path(item.get("Path"))
        and item["Path"].rpartition("/")[0] == directory
    ]
    blobs = _modelscope_tree_blobs(children)
    files = sorted(path for path in blobs if _supported_file(path))
    return {
        "directories": sorted(
            {item["Path"] for item in children if item.get("Type") == "tree"}
        ),
        "files": files,
        "file_sizes": {path: blobs[path] for path in files if blobs[path] is not None},
        "page": page,
        "total_pages": max(1, ceil(total / _TREE_PAGE_SIZE)),
    }


async def list_modelscope_dataset_directory(
    repository: str, revision: str, directory: str, page: int
) -> dict:
    _validate_source("modelscope", repository)
    if not _COMMIT.fullmatch(revision):
        raise InvalidException(message="Choose a pinned dataset revision")
    if directory and not _valid_path(directory):
        raise InvalidException(message="Choose a valid dataset directory")
    async with httpx.AsyncClient(follow_redirects=False, trust_env=False) as client:
        dataset_id = await _modelscope_dataset_id(client, repository)
        return await _modelscope_directory(
            client, dataset_id, revision.lower(), directory, page
        )


async def search_dataset_sources(provider: str, query: str) -> list[str]:
    """Find up to twenty public repositories on the selected Hub."""
    _validate_provider(provider)
    query = query.strip()
    if not 2 <= len(query) <= 120:
        raise InvalidException(message="Enter 2 to 120 characters to search the Hub")

    async with httpx.AsyncClient(follow_redirects=False, trust_env=False) as client:
        if provider == "huggingface":
            data = _json(
                await _get(
                    client,
                    f"{_HUGGINGFACE}/api/datasets",
                    _HUGGINGFACE_HOSTS,
                    params={"search": query, "limit": _SEARCH_RESULTS},
                )
            )
        else:
            data = _modelscope_data(
                await _get(
                    client,
                    _MODELSCOPE_DATASETS,
                    _MODELSCOPE_HOSTS,
                    params={
                        "Query": query,
                        "PageNumber": 1,
                        "PageSize": _SEARCH_RESULTS,
                    },
                )
            )
    if not isinstance(data, list):
        raise _hub_failure()
    result = []
    for item in data:
        if not isinstance(item, dict):
            continue
        if provider == "huggingface":
            if item.get("private") or item.get("gated"):
                continue
            name = item.get("id")
        else:
            if item.get("Visibility") != 5:
                continue
            name = f"{item.get('Namespace', '')}/{item.get('Name', '')}"
        if _valid_repository(name):
            result.append(name)
    return list(dict.fromkeys(result))[:_SEARCH_RESULTS]


def _nonnegative_int(value: object) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _browse_date(value: object) -> Optional[str]:
    try:
        if isinstance(value, str) and len(value) <= 40:
            date = datetime.fromisoformat(value)
            return date.astimezone(timezone.utc).isoformat() if date.tzinfo else None
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return datetime.fromtimestamp(value, timezone.utc).isoformat()
    except (OverflowError, OSError, ValueError):
        pass
    return None


def _browse_entry(provider: str, item: dict) -> Optional[dict]:
    if provider == "huggingface":
        if item.get("private") or item.get("gated") or item.get("disabled"):
            return None
        repository = item.get("id")
        likes = item.get("likes")
        downloads = item.get("downloads")
        updated_at = item.get("lastModified")
    else:
        namespace = item.get("Namespace")
        name = item.get("Name")
        if (
            item.get("Visibility") != 5
            or not isinstance(namespace, str)
            or not isinstance(name, str)
        ):
            return None
        repository = f"{namespace}/{name}"
        likes = item.get("Likes")
        downloads = item.get("Downloads")
        updated_at = item.get("LastUpdatedTime")

    if not _valid_repository(repository):
        return None
    return {
        "repository": repository,
        "likes": _nonnegative_int(likes),
        "downloads": _nonnegative_int(downloads),
        "updated_at": _browse_date(updated_at),
    }


async def browse_dataset_sources(
    provider: str, query: Optional[str], sort: DatasetSourceSort
) -> list[dict]:
    """Browse a bounded first page of public datasets using the Hub's native order."""
    _validate_provider(provider)
    query = (query or "").strip()
    if len(query) > 120:
        raise InvalidException(message="Enter at most 120 characters to search the Hub")

    async with httpx.AsyncClient(follow_redirects=False, trust_env=False) as client:
        if provider == "huggingface":
            params = {
                "limit": _BROWSE_RESULTS,
                "sort": _HUGGINGFACE_SORT[sort],
                "gated": "false",
                "expand": [
                    "private",
                    "gated",
                    "disabled",
                    "lastModified",
                    "likes",
                    "downloads",
                ],
            }
            if query:
                params["search"] = query
            data = _json(
                await _get(
                    client,
                    f"{_HUGGINGFACE}/api/datasets",
                    _HUGGINGFACE_HOSTS,
                    params=params,
                )
            )
        else:
            data = _modelscope_data(
                await _get(
                    client,
                    _MODELSCOPE_DATASETS,
                    _MODELSCOPE_HOSTS,
                    params={
                        "Query": query,
                        "Sort": "downloads" if sort == "downloads" else "",
                        "PageNumber": 1,
                        "PageSize": _BROWSE_RESULTS,
                    },
                )
            )
    if not isinstance(data, list):
        raise _hub_failure()

    results = {}
    for item in data:
        if isinstance(item, dict) and (entry := _browse_entry(provider, item)):
            results.setdefault(entry["repository"], entry)
            if len(results) == _BROWSE_RESULTS:
                break
    return list(results.values())


async def _resolve_hub_paths(
    client: httpx.AsyncClient,
    provider: str,
    repository: str,
    revision: Optional[str],
    *,
    files_metadata: bool = False,
) -> tuple[str, dict[str, Optional[int]], Optional[dict]]:
    if provider == "huggingface":
        info = await _huggingface_info(
            client,
            repository,
            _revision(revision) if revision else None,
            files_metadata=files_metadata,
        )
        siblings = info.get("siblings")
        if not isinstance(siblings, list):
            raise _hub_failure()
        if len(siblings) > _MAX_TREE_ENTRIES:
            _raise_size_limit(_MAX_METADATA_BYTES)
        paths = {
            item["rfilename"]: _nonnegative_int(item.get("size"))
            for item in siblings
            if isinstance(item, dict) and _valid_path(item.get("rfilename"))
        }
        return info["sha"].lower(), paths, None

    resolved = await _modelscope_revision(
        client, repository, _revision(revision or "HEAD")
    )
    dataset_id = await _modelscope_dataset_id(client, repository)
    paths = await _modelscope_paths(client, dataset_id, resolved)
    if paths is not None:
        return resolved, paths, None
    if not files_metadata:
        _raise_size_limit(_MAX_METADATA_BYTES)
    directory = await _modelscope_directory(client, dataset_id, resolved, "", 1)
    return (
        resolved,
        {path: directory["file_sizes"].get(path) for path in directory["files"]},
        directory,
    )


async def _read_pinned_file(
    client: httpx.AsyncClient,
    provider: str,
    repository: str,
    revision: str,
    path: str,
    limit: int,
) -> bytes:
    if provider == "huggingface":
        location = f"{_HUGGINGFACE}/datasets/{repository}/resolve/{revision}"
        return await _get(
            client,
            f"{location}/{quote(path, safe='/')}",
            _HUGGINGFACE_DOWNLOAD_HOSTS,
            limit=limit,
        )
    return await _get(
        client,
        f"{_MODELSCOPE}/api/v1/datasets/{repository}/repo",
        _MODELSCOPE_DOWNLOAD_HOSTS,
        params={"Source": "SDK", "Revision": revision, "FilePath": path},
        limit=limit,
    )


async def _read_dataset_card(
    client: httpx.AsyncClient,
    provider: str,
    repository: str,
    revision: str,
    paths: list[str],
) -> Optional[str]:
    path = next((entry for entry in paths if entry.lower() == "readme.md"), None)
    if path is None:
        return None
    try:
        body = await _read_pinned_file(
            client, provider, repository, revision, path, _MAX_README_BYTES
        )
        return body.decode("utf-8-sig")
    except (
        GatewayTimeoutException,
        InvalidException,
        NotFoundException,
        ServiceUnavailableException,
        UnicodeError,
    ):
        # A card is optional. A failed read should not hide the pinned files.
        return None


async def list_dataset_source_files(
    provider: str, repository: str, revision: Optional[str] = None
) -> dict:
    """Resolve a dataset revision and list its supported text files."""
    _validate_source(provider, repository)
    async with httpx.AsyncClient(follow_redirects=False, trust_env=False) as client:
        resolved, entries, _ = await _resolve_hub_paths(
            client, provider, repository, revision
        )
    return {
        "revision": resolved,
        "files": [path for path in sorted(entries) if _supported_file(path)],
    }


async def inspect_dataset_source(
    provider: str, repository: str, revision: Optional[str] = None
) -> dict:
    """Inspect a pinned repository's card and explicitly declared dataset splits."""
    _validate_source(provider, repository)
    async with httpx.AsyncClient(follow_redirects=False, trust_env=False) as client:
        resolved, entries, directory = await _resolve_hub_paths(
            client, provider, repository, revision, files_metadata=True
        )
        paths = sorted(entries)
        readme = await _read_dataset_card(
            client,
            provider,
            repository,
            resolved,
            ["README.md"] if directory else paths,
        )
    files = [path for path in paths if _supported_file(path)]
    return {
        "revision": resolved,
        "files": files,
        "file_sizes": {
            path: entries[path] for path in files if entries[path] is not None
        },
        "readme": readme,
        "configs": (
            catalog_configs(readme, paths, files) if readme and not directory else []
        ),
        **({"directory": directory} if directory else {}),
    }


async def read_dataset_source_file(
    provider: str, repository: str, revision: str, path: str
) -> dict:
    """Read a supported file at an immutable revision for preview and import."""
    _validate_source(provider, repository)
    revision = _revision(revision)
    if not _supported_file(path):
        raise InvalidException(
            message="Choose a JSON, JSONL, NDJSON or CSV dataset file"
        )

    async with httpx.AsyncClient(follow_redirects=False, trust_env=False) as client:
        if provider == "huggingface":
            if not _COMMIT.fullmatch(revision):
                info = await _huggingface_info(client, repository, revision)
                revision = info["sha"]
            revision = revision.lower()
        else:
            revision = await _modelscope_revision(client, repository, revision)
        raw = await _read_pinned_file(
            client, provider, repository, revision, path, _MAX_FILE_BYTES
        )
    try:
        content = raw.decode("utf-8")
    except UnicodeError as exc:
        raise InvalidException(
            message="The dataset file must use UTF-8 encoding"
        ) from exc
    return {
        "revision": revision,
        "content": content,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
