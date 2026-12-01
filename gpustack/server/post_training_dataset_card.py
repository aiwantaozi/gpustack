"""Resolve explicit dataset card splits against a pinned repository's file list."""

from fnmatch import fnmatchcase
from typing import TypeGuard

import yaml
from yaml.events import (
    AliasEvent,
    CollectionEndEvent,
    CollectionStartEvent,
)

_MAX_FRONTMATTER = 32 * 1024
_MAX_YAML_EVENTS = 1024
_MAX_YAML_DEPTH = 16
_MAX_SPLIT_FILES = 64
_CONFIG_FIELDS = {"config_name", "data_files", "default"}


def _load_frontmatter(text: str) -> dict:
    depth = 0
    try:
        for count, event in enumerate(yaml.parse(text, Loader=yaml.BaseLoader), 1):
            if count > _MAX_YAML_EVENTS or isinstance(event, AliasEvent):
                return {}
            if isinstance(event, CollectionStartEvent):
                depth += 1
            elif isinstance(event, CollectionEndEvent):
                depth -= 1
            if depth > _MAX_YAML_DEPTH:
                return {}
        # Only inspect plain data. The base loader does not interpret tags or
        # construct application objects from scalar values.
        data = yaml.load(text, Loader=yaml.BaseLoader)
    except (yaml.YAMLError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def _frontmatter(readme: str) -> dict:
    lines = readme.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    for index, line in enumerate(lines[1:], 1):
        if line in ("---", "..."):
            text = "\n".join(lines[1:index])
            if len(text.encode("utf-8")) <= _MAX_FRONTMATTER:
                return _load_frontmatter(text)
            break
    return {}


def _name(value: object) -> TypeGuard[str]:
    return (
        isinstance(value, str)
        and 0 < len(value) <= 128
        and value == value.strip()
        and all(char.isprintable() for char in value)
    )


def _matching_paths(pattern: object, paths: list[str]) -> list[str]:
    if not isinstance(pattern, str) or len(pattern) > 512:
        return []
    segments = pattern.removeprefix("./").split("/")
    if {"", ".", ".."} & set(segments) or segments.count("**") > 1:
        return []

    if "**" not in segments:
        return [path for path in paths if _matches_segments(path.split("/"), segments)]
    recursive = segments.index("**")
    prefix = segments[:recursive]
    suffix = segments[recursive + 1 :]
    matches = []
    for path in paths:
        parts = path.split("/")
        if len(parts) < len(prefix) + len(suffix):
            continue
        if _matches_segments(parts[: len(prefix)], prefix) and _matches_segments(
            parts[len(parts) - len(suffix) :], suffix
        ):
            matches.append(path)
    return matches


def _matches_segments(parts: list[str], pattern: list[str]) -> bool:
    return len(parts) == len(pattern) and all(
        fnmatchcase(part, segment) for part, segment in zip(parts, pattern)
    )


def _named_splits(data_files: object) -> list[tuple[object, object]]:
    if isinstance(data_files, dict):
        return list(data_files.items())
    if isinstance(data_files, list):
        return [
            (entry.get("split"), entry.get("path"))
            for entry in data_files
            if isinstance(entry, dict)
        ]
    return []


def _split_files(
    raw_paths: object, paths: list[str], supported: set[str]
) -> tuple[list[str], bool]:
    patterns = raw_paths if isinstance(raw_paths, list) else [raw_paths]
    files: dict[str, None] = {}
    if not patterns or len(patterns) > _MAX_SPLIT_FILES:
        return [], True
    for pattern in patterns:
        matches = _matching_paths(pattern, paths)
        if not matches or not supported.issuperset(matches):
            return [], True
        files.update(dict.fromkeys(matches))
        if len(files) > _MAX_SPLIT_FILES:
            return [], True
    return list(files), False


def catalog_configs(readme: str, paths: list[str], files: list[str]) -> list[dict]:
    """Return named splits with complete file lists, or an unavailable state."""
    configs = _frontmatter(readme).get("configs")
    if not isinstance(configs, list):
        return []
    supported = set(files)
    catalog: dict[str, dict] = {}
    for config in configs:
        if not isinstance(config, dict) or not _name(config.get("config_name")):
            continue
        name = config["config_name"]
        if name in catalog:
            # Conflicting configurations are ambiguous. Use file mode instead.
            return []
        splits: dict[str, dict] = {}
        for split, raw_paths in _named_splits(config.get("data_files")):
            if not _name(split):
                continue
            if split in splits or not _CONFIG_FIELDS.issuperset(config):
                split_files, unavailable = [], True
            else:
                split_files, unavailable = _split_files(raw_paths, paths, supported)
            splits[split] = {
                "name": split,
                "files": split_files,
                "unavailable": unavailable,
            }
        if splits:
            catalog[name] = {"name": name, "splits": list(splits.values())}
    return list(catalog.values())
