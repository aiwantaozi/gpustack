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
    ("sort", "hub_sort"),
    [
        ("trending", "trendingScore"),
        ("likes", "likes"),
        ("downloads", "downloads"),
        ("updated", "lastModified"),
    ],
)
async def test_browse_huggingface_keeps_public_repositories_and_stats(
    monkeypatch, sort, hub_sort
):
    def handle(request):
        params = request.url.params
        assert request.url.host == "huggingface.co"
        assert request.url.path == "/api/datasets"
        assert params["sort"] == hub_sort
        assert params["gated"] == "false"
        assert int(params["limit"]) == 60
        assert "search" not in params
        sample = {
            "id": "org/sample",
            "downloads": 123,
            "likes": 0,
            "lastModified": "2026-10-03T05:06:07.000Z",
        }
        return _payload(
            [
                {"id": "org/gated", "gated": "auto"},
                {"id": "org/private", "private": True},
                {"id": "org/disabled", "disabled": True},
                {"id": "org/../invalid"},
                sample,
                sample,
                {
                    "id": "org/no-stats",
                    "downloads": -1,
                    "likes": True,
                    "lastModified": "unavailable",
                },
            ]
        )

    _mock_hub(monkeypatch, handle)
    assert await sources.browse_dataset_sources("huggingface", None, sort) == [
        {
            "repository": "org/sample",
            "downloads": 123,
            "likes": 0,
            "updated_at": "2026-10-03T05:06:07+00:00",
        },
        {
            "repository": "org/no-stats",
            "downloads": None,
            "likes": None,
            "updated_at": None,
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sort", "hub_sort"),
    [("trending", ""), ("downloads", "downloads"), ("likes", ""), ("updated", "")],
)
async def test_browse_modelscope_bounds_results_and_uses_supported_sort(
    monkeypatch, sort, hub_sort
):
    def handle(request):
        params = request.url.params
        assert request.url.host == "www.modelscope.cn"
        assert request.url.path == "/api/v1/dolphin/datasets"
        assert params["Query"] == "sample"
        assert params["Sort"] == hub_sort
        assert params["PageNumber"] == "1"
        assert int(params["PageSize"]) == 60
        rows = [
            {"Namespace": "org", "Name": "private", "Visibility": 1},
            {"Namespace": "org", "Name": "missing-visibility"},
        ]
        rows.extend(
            {
                "Namespace": "org",
                "Name": f"sample-{index}",
                "Visibility": 5,
                "Downloads": 456,
                "Likes": 5,
                "LastUpdatedTime": 1791003967,
            }
            for index in range(65)
        )
        return _payload({"Code": 200, "Data": rows})

    _mock_hub(monkeypatch, handle)
    results = await sources.browse_dataset_sources("modelscope", " sample ", sort)
    assert len(results) == 60
    assert results[0] == {
        "repository": "org/sample-0",
        "downloads": 456,
        "likes": 5,
        "updated_at": "2026-10-03T05:06:07+00:00",
    }
    assert results[-1]["repository"] == "org/sample-59"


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


@pytest.mark.asyncio
async def test_catalog_uses_pinned_card_and_complete_split_file_sets(monkeypatch):
    readme = """---
configs:
- config_name: default
  data_files:
  - split: train
    path: [data/start.csv, data/**/*.jsonl]
  - split: mixed
    path: mixed/*
  - split: missing
    path: [data/start.csv, missing.csv]
- config_name: chat
  data_files:
  - split: validation
    path: validation.csv
---
# Pinned dataset card
"""

    def handle(request):
        if request.url.path == "/api/datasets/team/sample/revision/stable":
            assert request.url.params["blobs"] == "true"
            return _payload(
                {
                    "sha": _COMMIT,
                    "siblings": [{"rfilename": "data/start.csv", "size": 31}]
                    + [
                        {
                            "rfilename": name,
                            "size": 50 if name.endswith(".parquet") else None,
                        }
                        for name in (
                            "README.md",
                            "data/root.jsonl",
                            "data/sub/shard.jsonl",
                            "mixed/usable.csv",
                            "mixed/unsupported.parquet",
                            "validation.csv",
                        )
                    ],
                }
            )
        assert request.url.path == f"/datasets/team/sample/resolve/{_COMMIT}/README.md"
        return httpx.Response(200, stream=_Body(readme.encode()))

    _mock_hub(monkeypatch, handle)
    catalog = await sources.inspect_dataset_source(
        "huggingface", "team/sample", "stable"
    )
    assert catalog["revision"] == _COMMIT
    assert "# Pinned dataset card" in catalog["readme"]
    assert "mixed/unsupported.parquet" not in catalog["files"]
    assert catalog["file_sizes"] == {"data/start.csv": 31}
    assert catalog["configs"] == [
        {
            "name": "default",
            "splits": [
                {
                    "name": "train",
                    "files": [
                        "data/start.csv",
                        "data/root.jsonl",
                        "data/sub/shard.jsonl",
                    ],
                    "unavailable": False,
                },
                {"name": "mixed", "files": [], "unavailable": True},
                {"name": "missing", "files": [], "unavailable": True},
            ],
        },
        {
            "name": "chat",
            "splits": [
                {
                    "name": "validation",
                    "files": ["validation.csv"],
                    "unavailable": False,
                }
            ],
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "card",
    [
        None,
        "# Dataset with no declared splits",
        "---\nconfigs: [\n---\n# Bad metadata",
        "---\nconfigs:\n- config_name: default\n  data_files: train.csv\n---",
        "---\nfilename: &file train.csv\nconfigs:\n- config_name: default\n"
        "  data_files:\n  - split: train\n    path: *file\n---",
    ],
)
async def test_unusable_catalog_metadata_leaves_file_selection_available(
    monkeypatch, card
):
    def handle(request):
        if request.url.path == "/api/datasets/team/sample":
            return _payload(
                {
                    "sha": _COMMIT,
                    "siblings": [
                        {"rfilename": "train.csv"},
                        {"rfilename": "README.md"},
                    ],
                }
            )
        assert request.url.path.endswith(f"/resolve/{_COMMIT}/README.md")
        if card is None:
            return httpx.Response(404)
        return httpx.Response(200, stream=_Body(card.encode()))

    _mock_hub(monkeypatch, handle)
    catalog = await sources.inspect_dataset_source("huggingface", "team/sample")
    assert catalog["revision"] == _COMMIT
    assert catalog["files"] == ["train.csv"]
    assert catalog["configs"] == []


@pytest.mark.asyncio
async def test_modelscope_catalog_fetches_card_at_resolved_commit(monkeypatch):
    def handle(request):
        if request.url.path.endswith("/info/refs"):
            return httpx.Response(200, stream=_Body(_advertisement((_COMMIT, "HEAD"))))
        if request.url.path == "/api/v1/datasets/org/demo":
            return _payload({"Code": 200, "Data": {"Id": 42, "Visibility": 5}})
        if request.url.path == "/api/v1/datasets/42/repo/tree":
            assert request.url.params["Revision"] == _COMMIT
            return _payload(
                {
                    "Code": 200,
                    "Data": {
                        "TotalCount": 2,
                        "Files": [
                            {"Type": "blob", "Path": "README.md"},
                            {"Type": "blob", "Path": "train.jsonl", "Size": 37},
                        ],
                    },
                }
            )
        assert request.url.path == "/api/v1/datasets/org/demo/repo"
        assert request.url.params["Revision"] == _COMMIT
        assert request.url.params["FilePath"] == "README.md"
        return httpx.Response(200, stream=_Body(b"# ModelScope dataset"))

    _mock_hub(monkeypatch, handle)
    assert await sources.inspect_dataset_source("modelscope", "org/demo") == {
        "revision": _COMMIT,
        "readme": "# ModelScope dataset",
        "files": ["train.jsonl"],
        "file_sizes": {"train.jsonl": 37},
        "configs": [],
    }


@pytest.mark.asyncio
async def test_catalog_marks_split_unavailable_when_it_requires_over_64_files(
    monkeypatch,
):
    data = {
        "sha": _COMMIT,
        "siblings": [{"rfilename": "README.md"}]
        + [{"rfilename": f"data/{index:03d}.csv"} for index in range(65)],
    }
    readme = b"""---
configs:
- config_name: default
  data_files:
  - split: train
    path: data/*.csv
---
"""

    def handle(request):
        return (
            _payload(data)
            if "/api/" in request.url.path
            else httpx.Response(200, stream=_Body(readme))
        )

    _mock_hub(monkeypatch, handle)
    catalog = await sources.inspect_dataset_source("huggingface", "team/sample")
    assert len(catalog["files"]) == 65
    assert catalog["configs"][0]["splits"] == [
        {"name": "train", "files": [], "unavailable": True}
    ]


@pytest.mark.asyncio
async def test_large_modelscope_catalog_browses_one_directory_page_at_a_time(
    monkeypatch,
):
    tree_requests = []

    def handle(request):
        if request.url.path.endswith("/info/refs"):
            return httpx.Response(200, stream=_Body(_advertisement((_COMMIT, "HEAD"))))
        if request.url.path == "/api/v1/datasets/org/large":
            return _payload({"Code": 200, "Data": {"Id": 42, "Visibility": 5}})
        if request.url.path == "/api/v1/datasets/org/large/repo":
            assert request.url.params["Revision"] == _COMMIT
            assert request.url.params["FilePath"] == "README.md"
            return httpx.Response(200, stream=_Body(b"# Large dataset"))
        assert request.url.path == "/api/v1/datasets/42/repo/tree"
        params = request.url.params
        assert params["Revision"] == _COMMIT
        tree_requests.append(
            (params["Root"], params["Recursive"], params["PageNumber"])
        )
        if params["Recursive"] == "True":
            data = {"TotalCount": 18325, "Files": []}
        elif params["Root"] == "/":
            data = {
                "TotalCount": 4,
                "Files": [
                    {"Path": "images", "Type": "tree"},
                    {"Path": "README.md", "Type": "blob"},
                    {"Path": "data.json", "Type": "blob", "Size": 114122727},
                    {"Path": "asset.png", "Type": "blob", "Size": 132},
                ],
            }
        else:
            assert params["Root"] == "/images"
            assert params["PageNumber"] == "2"
            data = {
                "TotalCount": 101,
                "Files": [{"Path": "images/sample.jsonl", "Type": "blob", "Size": 20}],
            }
        return _payload({"Code": 200, "Data": data})

    _mock_hub(monkeypatch, handle)
    catalog = await sources.inspect_dataset_source("modelscope", "org/large")
    assert catalog["revision"] == _COMMIT
    assert catalog["readme"] == "# Large dataset"
    assert catalog["configs"] == []
    assert catalog["files"] == ["data.json"]
    assert catalog["directory"] == {
        "directories": ["images"],
        "files": ["data.json"],
        "file_sizes": {"data.json": 114122727},
        "page": 1,
        "total_pages": 1,
    }
    assert await sources.list_modelscope_dataset_directory(
        "org/large", _COMMIT, "images", 2
    ) == {
        "directories": [],
        "files": ["images/sample.jsonl"],
        "file_sizes": {"images/sample.jsonl": 20},
        "page": 2,
        "total_pages": 2,
    }
    assert tree_requests == [
        ("/", "True", "1"),
        ("/", "False", "1"),
        ("/images", "False", "2"),
    ]


@pytest.mark.asyncio
async def test_modelscope_directory_requires_valid_path_and_pinned_revision(
    monkeypatch,
):
    _mock_hub(monkeypatch, lambda _: pytest.fail("invalid directory reached the Hub"))
    with pytest.raises(InvalidException):
        await sources.list_modelscope_dataset_directory(
            "org/large", _COMMIT, "../images", 1
        )
    with pytest.raises(InvalidException):
        await sources.list_modelscope_dataset_directory(
            "org/large", "master", "images", 1
        )
