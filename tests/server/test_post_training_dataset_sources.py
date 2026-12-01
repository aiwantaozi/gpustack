import hashlib
import json

import httpx
import pytest

from gpustack.api.exceptions import (
    GatewayTimeoutException,
    InvalidException,
    NotFoundException,
    ServiceUnavailableException,
)
from gpustack.server import post_training_dataset_sources as sources

_COMMIT = "0123456789abcdef0123456789abcdef01234567"
_OLDER = "fedcba9876543210fedcba9876543210fedcba98"
_REAL_CLIENT = httpx.AsyncClient


class _Body(httpx.AsyncByteStream):
    def __init__(self, *chunks):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


def _payload(data):
    return httpx.Response(200, stream=_Body(json.dumps(data).encode()))


def _mock_hub(monkeypatch, handle):
    def observed(request):
        assert "authorization" not in request.headers
        assert request.headers["accept-encoding"] == "identity"
        return handle(request)

    def create(**kwargs):
        assert kwargs["follow_redirects"] is False
        assert kwargs["trust_env"] is False
        return _REAL_CLIENT(transport=httpx.MockTransport(observed), **kwargs)

    monkeypatch.setattr(sources.httpx, "AsyncClient", create)


def _packet(payload):
    return f"{len(payload) + 4:04x}".encode() + payload


def _advertisement(*records):
    return (
        b"001e# service=git-upload-pack\n0000"
        + b"".join(_packet(f"{commit} {ref}\n".encode()) for commit, ref in records)
        + b"0000"
    )


@pytest.mark.asyncio
async def test_huggingface_lists_at_resolved_head_and_reads_exact_bytes(monkeypatch):
    csv = b"question,answer\nhello,world\n"

    def handle(request):
        if request.url.path == "/api/datasets/team/sample":
            assert request.url.params.get_list("expand") == [
                "sha",
                "siblings",
                "private",
                "gated",
            ]
            return _payload(
                {
                    "sha": _COMMIT,
                    "gated": False,
                    "private": False,
                    "siblings": [
                        {"rfilename": "data/示例.csv"},
                        {"rfilename": "loader.py"},
                        {"rfilename": "large.parquet"},
                        {"rfilename": "data/index.ndjson"},
                        {"rfilename": "unsafe/../data.json"},
                    ],
                }
            )
        if request.url.host == "huggingface.co":
            assert (
                request.url.path
                == f"/datasets/team/sample/resolve/{_COMMIT}/data/示例.csv"
            )
            return httpx.Response(307, headers={"Location": "/api/resolve-cache/fixed"})
        assert request.url.host == "cdn-lfs.hf.co"
        return httpx.Response(200, stream=_Body(csv))

    def redirect_cache(request):
        if request.url.path == "/api/resolve-cache/fixed":
            return httpx.Response(
                302, headers={"Location": "https://cdn-lfs.hf.co/fixed"}
            )
        return handle(request)

    _mock_hub(monkeypatch, redirect_cache)
    catalog = await sources.list_dataset_source_files("huggingface", "team/sample")
    assert catalog == {
        "revision": _COMMIT,
        "files": ["data/index.ndjson", "data/示例.csv"],
    }
    read = await sources.read_dataset_source_file(
        "huggingface", "team/sample", catalog["revision"], "data/示例.csv"
    )
    assert read == {
        "revision": _COMMIT,
        "content": csv.decode(),
        "sha256": hashlib.sha256(csv).hexdigest(),
    }


@pytest.mark.asyncio
async def test_modelscope_tag_resolves_peeled_commit_in_tree_and_download(monkeypatch):
    content = b'{"instruction":"hello","output":"world"}\n'

    def handle(request):
        if request.url.path == "/datasets/org/demo.git/info/refs":
            assert request.url.params["service"] == "git-upload-pack"
            return httpx.Response(
                200,
                stream=_Body(
                    _advertisement(
                        (_OLDER, "HEAD\0multi_ack"),
                        (_OLDER, "refs/tags/stable"),
                        (_COMMIT, "refs/tags/stable^{}"),
                    )
                ),
            )
        if request.url.path == "/api/v1/datasets/org/demo":
            return _payload({"Code": 200, "Data": {"Id": 42, "Visibility": 5}})
        if request.url.path == "/api/v1/datasets/42/repo/tree":
            assert request.url.params["Revision"] == _COMMIT
            assert request.url.params["Recursive"] == "True"
            return _payload(
                {
                    "Code": 200,
                    "Data": {
                        "TotalCount": 2,
                        "Files": [
                            {"Type": "blob", "Path": "sub/text.jsonl"},
                            {"Type": "tree", "Path": "not-a-file.json"},
                        ],
                    },
                }
            )
        assert request.url.path == "/api/v1/datasets/org/demo/repo"
        assert request.url.params["Revision"] == _COMMIT
        assert request.url.params["FilePath"] == "sub/text.jsonl"
        return httpx.Response(200, stream=_Body(content))

    _mock_hub(monkeypatch, handle)
    catalog = await sources.list_dataset_source_files(
        "modelscope", "org/demo", "stable"
    )
    assert catalog == {"revision": _COMMIT, "files": ["sub/text.jsonl"]}
    result = await sources.read_dataset_source_file(
        "modelscope", "org/demo", catalog["revision"], "sub/text.jsonl"
    )
    assert result["content"] == content.decode()
    assert result["sha256"] == hashlib.sha256(content).hexdigest()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["huggingface", "modelscope"])
async def test_search_only_lists_public_repositories(monkeypatch, provider):
    def handle(request):
        if provider == "huggingface":
            assert request.url.path == "/api/datasets"
            assert request.url.params["search"] == "demo data"
            assert request.url.params["limit"] == "20"
            return _payload(
                [
                    {"id": "org/demo"},
                    {"id": "org/restricted", "private": True},
                    {"id": "org/gated", "gated": "manual"},
                    {"id": "org/demo"},
                    {"id": "invalid"},
                ]
            )
        assert request.url.path == "/api/v1/dolphin/datasets"
        assert request.url.params["Query"] == "demo data"
        assert request.url.params["PageSize"] == "20"
        return _payload(
            {
                "Code": 200,
                "Data": [
                    {"Namespace": "org", "Name": "demo", "Visibility": 5},
                    {"Namespace": "org", "Name": "restricted", "Visibility": 1},
                ],
            }
        )

    _mock_hub(monkeypatch, handle)
    assert await sources.search_dataset_sources(provider, " demo data ") == ["org/demo"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "repository", "revision", "path"),
    [
        ("other", "safe/repo", _COMMIT, "file.jsonl"),
        ("huggingface", "https://other.example/safe/repo", _COMMIT, "file.json"),
        ("huggingface", "safe/repo", "main/../other", "file.json"),
        ("modelscope", "safe/repo", _COMMIT, "../loader.json"),
        ("modelscope", "safe/repo", _COMMIT, "loader.py"),
    ],
)
async def test_invalid_source_is_rejected_before_network(
    monkeypatch, provider, repository, revision, path
):
    def unreachable(request):
        pytest.fail("Invalid dataset selector made a network request")

    _mock_hub(monkeypatch, unreachable)
    with pytest.raises(InvalidException):
        await sources.read_dataset_source_file(provider, repository, revision, path)


@pytest.mark.asyncio
async def test_external_redirect_is_rejected_without_following_it(monkeypatch):
    requests = []

    def handle(request):
        requests.append(request.url.host)
        return httpx.Response(
            302, headers={"Location": "https://external.example/dataset.jsonl"}
        )

    _mock_hub(monkeypatch, handle)
    with pytest.raises(ServiceUnavailableException):
        await sources.read_dataset_source_file(
            "huggingface", "safe/repo", _COMMIT, "file.jsonl"
        )
    assert requests == ["huggingface.co"]


@pytest.mark.asyncio
async def test_streamed_file_limit_applies_without_content_length(monkeypatch):
    monkeypatch.setattr(sources, "_MAX_FILE_BYTES", 5)
    _mock_hub(
        monkeypatch,
        lambda request: httpx.Response(200, stream=_Body(b"123", b"456")),
    )
    with pytest.raises(InvalidException) as captured:
        await sources.read_dataset_source_file(
            "modelscope", "safe/repo", _COMMIT, "file.jsonl"
        )
    assert "1 MiB" in captured.value.message


@pytest.mark.asyncio
async def test_file_lookup_uses_a_recoverable_timeout(monkeypatch):
    def handle(request):
        raise httpx.ReadTimeout("raw upstream error", request=request)

    _mock_hub(monkeypatch, handle)
    with pytest.raises(GatewayTimeoutException):
        await sources.read_dataset_source_file(
            "huggingface", "safe/repo", _COMMIT, "file.json"
        )


@pytest.mark.asyncio
async def test_restricted_repository_is_reported_as_unavailable(monkeypatch):
    _mock_hub(
        monkeypatch,
        lambda request: _payload({"sha": _COMMIT, "private": True, "siblings": []}),
    )
    with pytest.raises(NotFoundException):
        await sources.list_dataset_source_files("huggingface", "safe/repo")
