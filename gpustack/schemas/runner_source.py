import dataclasses
import json
import logging
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple, Type, Union, get_args

from pydantic import BaseModel, Field, model_validator
from sqlalchemy import JSON, Column, Text
from sqlmodel import SQLModel, Field as SQLField
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack_runner import (
    BackendRunners,
    Runners,
    ServiceRunners,
    list_runners,
)
from gpustack_runner.runner import (
    Runner,
    build_backend_runners,
    build_service_runners,
)

from gpustack.mixins import BaseModelMixin
from .inference_backend import (
    built_in_backend_names_by_service,
    deployed_backend_versions,
)
from .role_images import (
    ROLE_IMAGE_SERVICES,
    RoleImage,
    RoleImageCatalog,
    RoleImageMetadata,
    RoleProgram,
    role_images_in_use,
)
from .source import SourceContent, SourceMixin, SourceTypeEnum
from .common import PaginatedList, pydantic_column_type

logger = logging.getLogger(__name__)

# Natural key across the packaged catalog and the official layer; two rows
# sharing it describe the same slot, official wins (see ``merged_runners``).
_KEY_FIELDS: Tuple[str, ...] = (
    "backend",
    "backend_version",
    "backend_variant",
    "service",
    "service_version",
    "platform",
)

# All packaged ``Runner`` fields in a stable order, to serialize an override row
# back to canonical JSON for a source's ``content``.
_RUNNER_FIELDS: Tuple[str, ...] = (
    "backend",
    "backend_version",
    "original_backend_version",
    "backend_variant",
    "service",
    "service_version",
    "platform",
    "docker_image",
    "deprecated",
    "dependencies",
)

_ARTIFACT_FIELDS = {
    "image_manifest_digest": "manifest_digest",
    "image_index_digest": "index_digest",
    "dependency_probe": "dependency_probe",
    "bundles": "router_entrypoints",
    "role_image": "role_image",
}
_PACKAGE_RUNNER_FIELDS = frozenset(field.name for field in dataclasses.fields(Runner))
_OFFICIAL_CPU_ROUTERS = {
    "vllm-router": ("vllm/vllm-router", "vLLM Router"),
    "sgl-router": ("lmsysorg/sgl-router", "sgl-router"),
}


# Older Runner packages lack the optional artifact fields published by runner sources.
_OMIT_NONE = {"dataclasses_json": {"exclude": lambda value: value is None}}


@dataclasses.dataclass(kw_only=True)
class _ArtifactRunner(Runner):
    image_manifest_digest: Optional[str] = dataclasses.field(
        default=None, metadata=_OMIT_NONE
    )
    image_index_digest: Optional[str] = dataclasses.field(
        default=None, metadata=_OMIT_NONE
    )
    dependency_probe: Optional[Dict] = dataclasses.field(
        default=None, metadata=_OMIT_NONE
    )
    bundles: Optional[List[Dict]] = dataclasses.field(default=None, metadata=_OMIT_NONE)


# Exact-match filter keys the merge helpers accept (the ``list_runners`` subset
# the three consumers use); ``*_prefix`` filters are rejected, not ignored.
_FILTER_KEYS = frozenset(_KEY_FIELDS)


class RunnerOverrideEntryBase(SQLModel):
    """The fields shared by stored and worker-facing runner overrides."""

    backend: str = SQLField(index=True)
    backend_version: str = SQLField(default="")
    original_backend_version: str = SQLField(default="")
    backend_variant: str = SQLField(default="")
    service: str = SQLField(index=True)
    service_version: str = SQLField(default="")
    platform: str = SQLField(default="")
    docker_image: str = SQLField(sa_column=Column(Text, nullable=False))
    deprecated: bool = SQLField(default=False)
    # Package versions the image was probed to carry, which is what a cache
    # provider reads its release line off. These rows stand in for the packaged
    # catalog whole, so what they do not carry, nothing else has. None is a row
    # no probe has run over, distinct from an empty map only to a reader — a
    # version comes of neither.
    dependencies: Optional[Dict[str, str]] = SQLField(
        sa_column=Column(JSON), default=None
    )

    # Which source produced this row (last writer wins a key), same shape as
    # ``CatalogModelEntry``. Workers merge overrides without a DB session, so the
    # replace-or-layer decision has to travel with the entries themselves.
    source_name: str = SQLField(default="")
    source_type: SourceTypeEnum = SQLField(default=SourceTypeEnum.BUILTIN)
    # Reserved for future multi-tenancy; excluded from serialized responses.
    owner_principal_id: Optional[int] = SQLField(default=None, exclude=True)


class RunnerArtifact(BaseModel):
    manifest_digest: Optional[str] = Field(default=None, max_length=71)
    index_digest: Optional[str] = Field(default=None, max_length=71)
    dependency_probe: Optional[Dict] = None
    router_entrypoints: Optional[List[Dict]] = None
    role_image: Optional[RoleImageMetadata] = None


class RunnerOverrideEntry(RunnerOverrideEntryBase, BaseModelMixin, table=True):
    __tablename__ = "runner_override_entries"
    id: Optional[int] = SQLField(default=None, primary_key=True)
    artifact: Optional[RunnerArtifact] = SQLField(
        sa_column=Column(pydantic_column_type(RunnerArtifact, exclude_none=True)()),
        default=None,
    )


class RunnerOverrideEntryPublic(RunnerOverrideEntryBase):
    """Flat runner catalog fields consumed by Workers."""

    id: Optional[int]
    created_at: Optional[datetime]
    updated_at: Optional[datetime]
    image_manifest_digest: Optional[str] = Field(default=None, max_length=71)
    image_index_digest: Optional[str] = Field(default=None, max_length=71)
    dependency_probe: Optional[Dict] = None
    bundles: Optional[List[Dict]] = None
    role_image: Optional[Dict] = None

    @model_validator(mode="before")
    @classmethod
    def from_stored_entry(cls, value):
        if isinstance(value, RunnerOverrideEntry):
            return {
                **value.model_dump(exclude={"artifact"}),
                **_flatten_artifact(value),
            }
        return value


RunnerOverrideEntriesPublic = PaginatedList[RunnerOverrideEntryPublic]


# The admin's row of the runner source table. Runner has no BUILTIN row (its
# baseline is the in-code ``list_runners()`` catalog); OFFICIAL uses the shared
# ``OFFICIAL_SOURCE_NAME``.
CUSTOM_RUNNER_SOURCE_NAME = "custom"


class InferenceRunnerSource(SourceMixin, BaseModelMixin, table=True):
    """A source of runner overrides; the leader reconciles all enabled rows into
    ``RunnerOverrideEntry``. FILE holds an inline JSON array, URL fetches one;
    ``content`` is validated by ``normalize_runner_json``.
    """

    __tablename__ = "inference_runner_sources"
    id: Optional[int] = SQLField(default=None, primary_key=True)


def _runner_key(obj) -> Tuple:
    """Natural key for either a packaged ``Runner`` or a ``RunnerOverrideEntry``."""
    return tuple(getattr(obj, field) for field in _KEY_FIELDS)


def _is_role_runner(backend: str, service: str) -> bool:
    return backend == "cpu" and service in ROLE_IMAGE_SERVICES


def _is_role_row(entry: RunnerOverrideEntry) -> bool:
    """A standalone CPU role image rather than an inference runner: every ``cpu``
    row, including a service this version does not know, and any row carrying
    ``role_image``."""
    return entry.backend == "cpu" or (
        entry.artifact is not None and entry.artifact.role_image is not None
    )


def _to_runner(entry: Union[RunnerOverrideEntry, RunnerOverrideEntryPublic]) -> Runner:
    """Keep source artifact evidence available to P/D resolution."""
    data = _entry_to_dict(entry)
    if _ARTIFACT_FIELDS.keys() & (data.keys() - _PACKAGE_RUNNER_FIELDS):
        return _ArtifactRunner.from_dict(data)
    return Runner.from_dict(data)


def _entry_from_runner(runner: Runner) -> RunnerOverrideEntry:
    """Convert the flat catalog row to the override storage representation."""
    return _entry_from_dict(runner.to_dict())


def _filter_overrides(runners: Runners, **filters) -> Runners:
    """Apply the same exact-match filtering ``list_runners`` would, so
    overrides for an unrelated backend/service don't leak into a scoped query."""
    with_deprecated = filters.pop("with_deprecated", True)
    if with_deprecated is None:
        with_deprecated = True

    prefix_keys = [key for key in filters if key.endswith("_prefix")]
    if prefix_keys:
        raise ValueError(f"prefix filters are unsupported for overrides: {prefix_keys}")

    result: Runners = []
    for runner in runners:
        if not with_deprecated and runner.deprecated:
            continue
        if all(
            getattr(runner, key) == expected
            for key, expected in filters.items()
            if expected is not None and key in _FILTER_KEYS
        ):
            result.append(runner)
    return result


def merged_runners(overrides: List[RunnerOverrideEntry], **filters) -> Runners:
    """The runner catalog these override rows come to.

    - Whole-content replacement, as ``order_source_contents`` does it for the other
      two kinds: the rows stand in for the packaged catalog rather than layering
      over it per key, which is what lets a coordinate be *withdrawn*.
    - Decided here rather than in ``order_source_contents`` because runner's
      baseline is in-code, not a BUILTIN source row.
    - Decided on the *unfiltered* rows: a scoped query the document has nothing for
      comes back empty instead of falling back to images it replaced.
    """
    if overrides:
        return _filter_overrides(
            [
                _to_runner(override)
                for override in overrides
                if not _is_role_row(override)
            ],
            **filters,
        )
    return [runner for runner in list_runners(**filters) if runner.backend != "cpu"]


def merged_backend_runners(
    overrides: List[RunnerOverrideEntry], **filters
) -> BackendRunners:
    """Backend-grouped view of the merged runners (reuses the package grouping)."""
    return build_backend_runners(merged_runners(overrides, **filters))


def merged_service_runners(
    overrides: List[RunnerOverrideEntry], **filters
) -> ServiceRunners:
    """Service-grouped view of the merged runners (reuses the package grouping)."""
    return build_service_runners(merged_runners(overrides, **filters))


# Fields a runner-override entry must carry non-empty; the rest
# (backend_version / original_backend_version / backend_variant) default to "".
_REQUIRED_ENTRY_FIELDS: Tuple[str, ...] = (
    "backend",
    "service",
    "service_version",
    "platform",
    "docker_image",
)


def _decode_runner_rows(
    raw: Optional[str], strict: bool = False
) -> List[RunnerOverrideEntry]:
    """Parse and validate runner-override JSON against the packaged ``Runner``
    schema, returning unsaved ``RunnerOverrideEntry`` rows. Missing required
    fields are rejected by entry index; raises ``ValueError``.

    A field this version does not know is dropped rather than rejected: one added
    key would otherwise freeze runner updates on every older installation.
    ``strict`` raises on it instead (see ``normalize_runner_json``).
    """
    try:
        raw_entries = json.loads(raw or "")
    except (TypeError, json.JSONDecodeError) as e:
        raise ValueError(f"content is not valid JSON: {e}")
    if not isinstance(raw_entries, list):
        raise ValueError("content must be a JSON array of runner entries")

    known_fields = set(_RUNNER_FIELDS) | set(_ARTIFACT_FIELDS)
    # One added key lands on every entry, so report the whole set once.
    unknown_fields: Set[str] = set()
    entries: List[RunnerOverrideEntry] = []
    for index, item in enumerate(raw_entries):
        if not isinstance(item, dict):
            raise ValueError(f"entry #{index} must be a JSON object")
        unknown_fields.update(str(key) for key in item if key not in known_fields)
        known = {key: value for key, value in item.items() if key in known_fields}
        if not strict and isinstance(known.get("role_image"), dict):
            known["role_image"] = _readable_role_metadata(
                known["role_image"], item.get("service"), unknown_fields
            )
        try:
            missing = [key for key in _REQUIRED_ENTRY_FIELDS if not item.get(key)]
            if missing:
                raise ValueError(
                    f"entry #{index} is missing required field(s): "
                    f"{', '.join(missing)}"
                )
            entries.append(_entry_from_dict(known))
        except ValueError as exc:
            # A role image this version cannot read is not an engine it needs.
            if strict or not (item.get("backend") == "cpu" or "role_image" in item):
                if missing:
                    raise
                raise ValueError(f"entry #{index} is invalid: {exc}") from exc
            _skip_role_row(index, item, exc)
    if unknown_fields:
        listed = ", ".join(sorted(unknown_fields))
        if strict:
            raise ValueError(f"unknown runner field(s): {listed}")
        logger.warning(
            f"Ignoring runner field(s) this version does not know: {listed}. "
            f"The document was published for a newer GPUStack."
        )
    return entries


def _readable_role_metadata(value: Dict, service: Any, dropped: Set[str]) -> Dict:
    """``role_image`` reduced to what this version reads: unknown keys at any
    depth, and programs the service does not carry here, go with a warning, so a
    newer catalog still yields the images this version can launch."""
    known = _known_keys(RoleImageMetadata, value, "role_image", dropped)
    programs = known.get("programs")
    if isinstance(programs, list):
        names = ROLE_IMAGE_SERVICES.get(str(service), set())
        readable = [
            program
            for program in programs
            if not isinstance(program, dict) or program.get("name") in names
        ]
        if len(readable) != len(programs):
            dropped.add(f"role_image.programs of {service}")
        known["programs"] = readable
    return known


def _known_keys(model: Type[BaseModel], value: Any, path: str, dropped: Set[str]):
    if not isinstance(value, dict):
        return value
    known = {}
    for key, item in value.items():
        field = model.model_fields.get(key)
        if field is None:
            dropped.add(f"{path}.{key}")
            continue
        nested = _nested_model(field.annotation)
        if nested is not None and isinstance(item, list):
            item = [
                _known_keys(nested, part, f"{path}.{key}", dropped) for part in item
            ]
        elif nested is not None:
            item = _known_keys(nested, item, f"{path}.{key}", dropped)
        known[key] = item
    return known


def _nested_model(annotation: Any) -> Optional[Type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    for arg in get_args(annotation):
        nested = _nested_model(arg)
        if nested is not None:
            return nested
    return None


def _skip_role_row(index: int, item: Any, exc: Exception) -> None:
    service = getattr(item, "service", None) or (
        item.get("service") if isinstance(item, dict) else None
    )
    image = getattr(item, "docker_image", None) or (
        item.get("docker_image") if isinstance(item, dict) else None
    )
    logger.warning(
        f"Skipping Runner role image entry #{index} ({service} {image}) this "
        f"version cannot read: {exc}"
    )


def _role_rows(
    entries: List[RunnerOverrideEntry], strict: bool
) -> List[Tuple[RunnerOverrideEntry, Optional[RoleImage]]]:
    """Each row with the role image it publishes (``None`` for an engine row).

    A role row that does not resolve to a usable image, or collides with an
    earlier one, raises ``ValueError`` naming it when ``strict``; otherwise it is
    dropped with a warning, so it never holds back the rest of the catalog.
    """
    keys: Set[Tuple] = set()
    targets: Set[Tuple[str, str]] = set()
    rows = []
    for index, entry in enumerate(entries):
        try:
            image = _role_image(entry)
            if image is not None:
                key = _runner_key(entry)
                if key in keys:
                    raise ValueError("duplicate Runner coordinate for role image")
                if (image.image, image.platform) in targets:
                    raise ValueError("duplicate role image tag and platform")
                keys.add(key)
                targets.add((image.image, image.platform))
        except ValueError as exc:
            if strict:
                raise ValueError(f"entry #{index} is invalid: {exc}") from exc
            _skip_role_row(index, entry, exc)
            continue
        rows.append((entry, image))
    return rows


def _parse_runner_json(
    raw: Optional[str], strict: bool = False
) -> List[RunnerOverrideEntry]:
    """Decode and validate a runner document. ``strict`` raises on anything this
    version would drop: unknown fields and unreadable role images."""
    entries = _decode_runner_rows(raw, strict)
    return [entry for entry, _ in _role_rows(entries, strict)]


def normalize_runner_json(raw: Optional[str], strict: bool = False) -> str:
    """Validate raw runner JSON and return the canonical text stored in a
    source's ``content`` (the ``normalize`` the probe applies). Raises
    ``ValueError`` on malformed input; otherwise re-serializes to a stable form.

    ``strict`` names what would be dropped instead of dropping it — for the
    configuration API only (see ``SourceConfigSpec.normalize``).
    """
    entries = _parse_runner_json(raw, strict)
    if not entries:
        raise ValueError("An active Runner source cannot publish an empty catalog")
    return json.dumps(
        [_entry_to_dict(entry) for entry in entries], ensure_ascii=False, sort_keys=True
    )


def _compact_entrypoint(bundle: Dict, dependencies: Dict[str, str]) -> Dict:
    """Reuse an installed package version for its Python entrypoint."""
    name = bundle.get("name")
    if (
        bundle.get("launch_mode") in ("python_launcher", "python_module")
        and "dependency" not in bundle
        and isinstance(name, str)
        and name in dependencies
        and dependencies[name] == bundle.get("version")
    ):
        compact = dict(bundle, dependency=name)
        del compact["version"]
        return compact
    return bundle


def _entry_from_dict(value: Dict) -> RunnerOverrideEntry:
    entry = RunnerOverrideEntry.model_validate(value)
    fields = {
        stored: value[wire]
        for wire, stored in _ARTIFACT_FIELDS.items()
        if value.get(wire) is not None
    }
    if fields:
        artifact = RunnerArtifact.model_validate(fields)
        if artifact.router_entrypoints is not None:
            artifact.router_entrypoints = [
                _compact_entrypoint(bundle, entry.dependencies or {})
                for bundle in artifact.router_entrypoints
            ]
        entry.artifact = artifact
    return entry


def _flatten_artifact(entry: RunnerOverrideEntry) -> Dict:
    """Reconstruct the existing catalog fields from a stored artifact."""
    if entry.artifact is None:
        return {}
    fields = {
        wire: value
        for wire, stored in _ARTIFACT_FIELDS.items()
        if (value := getattr(entry.artifact, stored)) is not None
    }
    if entry.artifact.role_image is not None:
        fields["role_image"] = entry.artifact.role_image.model_dump(
            mode="json", exclude_none=True
        )
    if entry.artifact.router_entrypoints is not None:
        bundles = []
        for bundle in entry.artifact.router_entrypoints:
            expanded = dict(bundle)
            dependency = expanded.pop("dependency", None)
            if dependency is not None:
                expanded.setdefault("name", dependency)
                if "version" not in expanded:
                    version = (entry.dependencies or {}).get(dependency)
                    if version is None:
                        logger.warning(
                            "Skipping a Router entrypoint with an unknown dependency "
                            "version in Runner override entry %s.",
                            entry.id,
                        )
                        continue
                    expanded["version"] = version
            bundles.append(expanded)
        fields["bundles"] = bundles
    return fields


def _role_image(entry: RunnerOverrideEntry) -> Optional[RoleImage]:
    artifact = entry.artifact
    metadata = artifact.role_image if artifact else None
    if not _is_role_runner(entry.backend, entry.service):
        if metadata is not None:
            raise ValueError("role_image requires a reserved CPU role service")
        if entry.backend == "cpu":
            raise ValueError(f"unknown CPU role service {entry.service}")
        return None
    if metadata is None:
        official = _OFFICIAL_CPU_ROUTERS.get(entry.service)
        if official is None:
            return None
        repository, name = official
        version = entry.service_version
        if not re.fullmatch(
            r"[0-9]+\.[0-9]+\.[0-9]+", version
        ) or not _is_official_reference(entry.docker_image, f"{repository}:v{version}"):
            raise ValueError(
                "Nonstandard Router repositories and tags require role_image"
            )
        metadata = RoleImageMetadata(
            programs=[
                RoleProgram(
                    name=name,
                    version=version,
                    entrypoint=[f"/usr/local/bin/{entry.service}"],
                ),
            ],
        )
    if any(
        program.name not in ROLE_IMAGE_SERVICES[entry.service]
        for program in metadata.programs
    ):
        raise ValueError(f"role_image programs must belong to {entry.service}")
    if artifact is None or artifact.manifest_digest is None:
        raise ValueError("A Router catalog image requires image_manifest_digest")
    return RoleImage(
        **metadata.model_dump(),
        image=entry.docker_image,
        platform=entry.platform,
        manifest_digest=artifact.manifest_digest,
        index_digest=artifact.index_digest,
        release=entry.service_version,
        deprecated=entry.deprecated,
    )


def _is_official_reference(image: str, reference: str) -> bool:
    """``reference`` on Docker Hub or under a registry mirror's host. The image is
    pulled by its manifest digest, so a mirror serves the verified bytes or none.
    """
    image = image.removeprefix("docker.io/")
    if image == reference:
        return True
    host, _, path = image.partition("/")
    return path == reference and ("." in host or ":" in host or host == "localhost")


def role_images_from_runner_entries(
    entries: List[RunnerOverrideEntry],
    *,
    authoritative: bool = False,
    validate: bool = False,
) -> Optional[RoleImageCatalog]:
    """Read typed standalone images from the same rows as the engine catalog.

    ``validate`` raises on a role row that does not resolve; otherwise, as for
    stored rows, it is skipped with a warning.
    """
    images = [image for _, image in _role_rows(entries, validate) if image is not None]
    # A remote catalog may intentionally publish engines without standalone roles.
    if images or (authoritative and entries):
        return RoleImageCatalog(schema_version=1, images=images)
    return None


def _stored_role_image(entry: RunnerOverrideEntry) -> Optional[RoleImage]:
    try:
        return _role_image(entry)
    except ValueError:
        logger.warning("Skipping an invalid stored role image for %s", entry.service)
        return None


def role_images_from_runner_json(
    raw: Optional[str], *, authoritative: bool = False
) -> Optional[RoleImageCatalog]:
    if not raw:
        return None
    return role_images_from_runner_entries(
        _decode_runner_rows(raw), authoritative=authoritative, validate=True
    )


def _entry_to_dict(
    entry: Union[RunnerOverrideEntry, RunnerOverrideEntryPublic],
) -> Dict:
    """Canonical dict form of an override row (the packaged Runner fields)."""
    fields = {field: getattr(entry, field) for field in _RUNNER_FIELDS}
    if isinstance(entry, RunnerOverrideEntry):
        fields.update(_flatten_artifact(entry))
    else:
        fields.update(
            {
                field: getattr(entry, field)
                for field in _ARTIFACT_FIELDS
                if getattr(entry, field) is not None
            }
        )
    return fields


def runner_entries_from_sources(
    sources: List[SourceContent],
) -> List[RunnerOverrideEntry]:
    """The override rows the ordered sources produce: parsed, stamped with their
    source, merged by natural key (later source wins).

    Shared by the reconcile and the pre-write check, so both answer "what does
    this set of sources come to" identically — a check modelling the merge
    differently would pass writes the reconcile then makes unschedulable.

    An unparseable source is skipped, not fatal to the kind — the others still
    serve. All of them unreadable raises instead: an empty result is what a
    document deliberately carrying nothing looks like, and the caller would clear
    the override table over it.
    """
    merged: Dict[Tuple, RunnerOverrideEntry] = {}
    role_keys: Dict[Tuple[str, str], Tuple] = {}
    role_targets_by_key: Dict[Tuple, Tuple[str, str]] = {}
    skipped: List[str] = []
    for source in sources:
        try:
            entries = _parse_runner_json(source.content)
        except ValueError as e:
            logger.error(f"Skipping unreadable runner source {source.name}: {e}")
            skipped.append(source.name)
            continue
        for entry in entries:
            entry.source_name = source.name
            entry.source_type = source.source_type
            key = _runner_key(entry)
            if old_target := role_targets_by_key.pop(key, None):
                if role_keys.get(old_target) == key:
                    del role_keys[old_target]
            image = _stored_role_image(entry)
            if image is not None:
                target = (image.image, image.platform)
                previous_key = role_keys.get(target)
                if previous_key is not None and previous_key != key:
                    merged.pop(previous_key, None)
                    role_targets_by_key.pop(previous_key, None)
                role_keys[target] = key
                role_targets_by_key[key] = target
            merged[key] = entry
    if skipped and len(skipped) == len(sources):
        raise ValueError(f"no runner source could be read: {', '.join(skipped)}")
    return list(merged.values())


def runner_versions(overrides: List[RunnerOverrideEntry]) -> Set[Tuple[str, str]]:
    """The ``(service, service_version)`` coordinates these overrides leave
    available, resolved exactly as ``merged_runners`` resolves them — the set a
    deployment has to find itself in (``service`` is a built-in backend's name,
    ``service_version`` the version a model pins).

    Pass the stored rows for what is available now, or ``runner_entries_from_sources``
    of a proposed write for what it would leave; the latter is how the pre-write
    check asks before the write lands.
    """
    return {
        (runner.service, runner.service_version) for runner in merged_runners(overrides)
    }


async def _pinned_coordinates(
    session: AsyncSession,
) -> Dict[Tuple[str, str], List[str]]:
    """The ``(service, service_version)`` coordinates a live deployment pins, to
    the models pinning them: ``deployed_backend_versions`` across the same name
    bridge the pre-write check crosses (a model says ``vLLM``, a runner
    ``vllm``)."""
    service_by_backend = {
        backend_name: service
        for service, backend_name in built_in_backend_names_by_service().items()
    }
    return {
        (service_by_backend[backend_name], version): models
        for (backend_name, version), models in (
            await deployed_backend_versions(session)
        ).items()
        if backend_name in service_by_backend
    }


async def _role_survivors(
    session: AsyncSession,
    existing_rows: List[RunnerOverrideEntry],
    entries: List[RunnerOverrideEntry],
) -> Set[Tuple]:
    """Keys of stored role rows a live deployment still uses, which the incoming
    rows withdraw. A row the incoming document also publishes under another key
    (same tag and platform) is superseded rather than kept, since the catalog
    holds one image per tag and platform."""
    if not entries:
        return set()
    updated_keys = {_runner_key(entry) for entry in entries}
    incoming = {
        (image.image, image.platform)
        for _, image in _role_rows(entries, strict=False)
        if image is not None
    }
    withdrawn = {
        _runner_key(entry): image
        for entry in existing_rows
        if _runner_key(entry) not in updated_keys
        and (image := _stored_role_image(entry)) is not None
        and (image.image, image.platform) not in incoming
    }
    if not withdrawn:
        return set()
    in_use = await role_images_in_use(session)
    survivors = {key for key, image in withdrawn.items() if in_use(image)}
    for key in sorted(survivors):
        image = withdrawn[key]
        logger.warning(
            f"Runner source no longer carries role image {image.image} "
            f"({image.platform}), kept because a live deployment uses it."
        )
    return survivors


async def reconcile_runner_overrides(
    session: AsyncSession, sources: List[SourceContent]
) -> None:
    """Rewrite ``RunnerOverrideEntry`` from the ordered sources: each is parsed and
    merged by natural key (later source wins), then the table is replaced
    atomically. Empty input clears it, falling the cluster back to the packaged
    catalog.

    Coordinates a live deployment pins survive a document that dropped them, so
    an upstream mistake cannot leave a pinned model with no image; the rest of
    the document still applies, and the survivor's rows go on the first reconcile
    after its deployment does. Whole-group per coordinate: one
    ``(service, service_version)`` spans a row per platform / variant, and half of
    one resolves for some hardware and fails for the rest. Never on empty input,
    where the baseline taking over is complete and a single surviving row would
    stop ``merged_runners`` falling back to it at all.

    Nothing readable raises before any write, rather than making every model
    pinned to a remote-only version unschedulable.
    """
    entries = runner_entries_from_sources(sources)
    existing_rows = await RunnerOverrideEntry.all(session)
    # Off the rows, not ``runner_versions``: that falls back to the package on an
    # empty table, so every packaged coordinate would read as dropped.
    proposed = {(entry.service, entry.service_version) for entry in entries}
    dropped = {(row.service, row.service_version) for row in existing_rows} - proposed
    survivors: Dict[Tuple[str, str], List[str]] = {}
    if entries and dropped:
        pinned = await _pinned_coordinates(session)
        survivors = {
            coordinate: models
            for coordinate, models in pinned.items()
            if coordinate in dropped
        }
        for (service, version), models in sorted(survivors.items()):
            logger.warning(
                f"Runner source no longer carries {service} {version}, kept because "
                f"it is deployed by: {', '.join(sorted(models))}. Migrate those "
                f"models off it; the coordinate goes away once they are gone."
            )
    role_survivors = await _role_survivors(session, existing_rows, entries)
    # Delete + insert in one transaction so a partial failure never empties the
    # table: an empty one is not a smaller catalog but no override layer at all
    # — every consumer falls back to the packaged catalog (see
    # ``merged_runners``), and the coordinates the admin's document added, or
    # withdrew, go with it.
    for existing in existing_rows:
        if (existing.service, existing.service_version) in survivors or _runner_key(
            existing
        ) in role_survivors:
            continue
        await existing.delete(session, auto_commit=False)
    for entry in entries:
        await RunnerOverrideEntry.create(session, entry, auto_commit=False)
    await session.commit()
