"""Strict YAML and TOML config sources for the Flext config/settings layer.

Public home of ``FlextStrictYamlConfigSource`` (ADR-018: root-facade exports of
private root modules must follow the module suffix contract; a source class
has no ``Config``/``Settings`` suffix, so it lives in a public owner module).
The strict loader is an implementation detail of this foundational source,
so configuration ingress does not depend on generated private-package exports.
Its native JSON annotations keep this layer-zero bridge independent of its own
facades, whose construction consumes the configuration it loads.
Scalar registration uses the minimal configuration protocol only as a static
annotation; runtime still calls the original loader, without importing a facade
or modifying the library's global dumper registry.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence, Sequence as _Sequence
from functools import lru_cache
from importlib.resources.abc import Traversable
from pathlib import Path, Path as _Path
from typing import TYPE_CHECKING, ClassVar, cast, override

from pydantic import JsonValue, TypeAdapter
from pydantic.config import JsonDict
from pydantic_settings import BaseSettings, YamlConfigSettingsSource
from pydantic_settings.sources import ConfigFileSourceType, PathType
from pydantic_settings.sources.utils import InitState
from yaml import CSafeLoader, ScalarNode, YAMLError
from yaml.constructor import ConstructorError, SafeConstructor
from yaml.resolver import BaseResolver

if TYPE_CHECKING:
    from typing import IO

    from yaml import MappingNode


class FlextStrictYamlConfigSource(YamlConfigSettingsSource):
    """Pydantic settings source backed by the unique-key safe loader.

    Accepts an optional ``transform`` callable applied to the fully merged
    YAML data before pydantic validates it. Subclasses of ``FlextConfig``
    use this to apply env-expansion, filtering, or section reshaping without
    reinstantiating the source or overriding ``settings_customise_sources``.
    """

    JSON_VALUE_ADAPTER: ClassVar[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
    """Adapter validating every loaded YAML document; built once per process."""
    TOML_SUFFIX: ClassVar[str] = ".toml"
    """Suffix selecting the native TOML grammar instead of the YAML one."""

    class UniqueKeyLoader(CSafeLoader):
        """libyaml safe loader rejecting duplicate and non-string mapping keys.

        Mapping nodes are constructed through ``construct_unique_mapping``,
        which fails the load with a marked ``UniqueKeyError`` when a key
        repeats or a key is not a string, keeping config files unambiguous.
        """

        @staticmethod
        def construct_unique_mapping(
            loader: CSafeLoader,
            node: MappingNode,
            *,
            deep: bool = False,
        ) -> JsonDict:
            """Construct one mapping without silently replacing a declared key.

            Merge keys flatten first (SafeLoader semantics): anchored pairs
            enter as defaults, an explicit pair may override one, and a
            duplicated explicit key stays a loud parse error.

            Returns:
                The parsed JSON-compatible mapping.

            Raises:
                ConstructorError: If a key is not a string or is duplicated.

            """
            declared: set[str] = set()
            for key_node, _value_node in node.value:
                if key_node.tag == "tag:yaml.org,2002:merge":
                    continue
                if (
                    not isinstance(key_node, ScalarNode)
                    or key_node.tag != BaseResolver.DEFAULT_SCALAR_TAG
                ):
                    msg = "while constructing a config mapping"
                    raise ConstructorError(
                        msg,
                        node.start_mark,
                        "config mapping keys must be strings",
                        key_node.start_mark,
                    )
                key = loader.construct_scalar(key_node)
                if key in declared:
                    msg = "while constructing a config mapping"
                    raise ConstructorError(
                        msg,
                        node.start_mark,
                        f"duplicate config key: {key}",
                        key_node.start_mark,
                    )
                declared.add(key)
            loader.flatten_mapping(node)
            for key_node, _value_node in node.value:
                if (
                    not isinstance(key_node, ScalarNode)
                    or key_node.tag != BaseResolver.DEFAULT_SCALAR_TAG
                ):
                    msg = "while constructing a config mapping"
                    raise ConstructorError(
                        msg,
                        node.start_mark,
                        "config mapping keys must be strings",
                        key_node.start_mark,
                    )
            return cast(
                "JsonDict", SafeConstructor.construct_mapping(loader, node, deep=deep)
            )

        @staticmethod
        def construct_integer(loader: CSafeLoader, node: ScalarNode) -> int:
            """Construct an integer using the existing YAML 1.2 radix rules.

            Returns:
                The integer represented by the scalar node.

            """
            text = loader.construct_scalar(node)
            return (
                int(text, 0)
                if text.startswith("0o")
                else int(text, 16)
                if text.startswith("0x")
                else int(text, 10)
            )

    # Keep a loader-local YAML 1.2 resolver table before registering replacements.
    UniqueKeyLoader.yaml_implicit_resolvers = CSafeLoader.yaml_implicit_resolvers.copy()
    for first, resolvers in CSafeLoader.yaml_implicit_resolvers.items():
        UniqueKeyLoader.yaml_implicit_resolvers[first] = [
            entry
            for entry in resolvers
            if entry[0] not in {"tag:yaml.org,2002:bool", "tag:yaml.org,2002:int"}
        ]
    UniqueKeyLoader.add_constructor(
        BaseResolver.DEFAULT_MAPPING_TAG,
        UniqueKeyLoader.construct_unique_mapping,
    )

    @staticmethod
    def _register_scalar_rules(resolver: type[BaseResolver]) -> None:
        """Register YAML 1.2 scalars on the selected loader only."""
        resolver.add_implicit_resolver(
            "tag:yaml.org,2002:bool",
            re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
            list("tTfF"),
        )
        resolver.add_implicit_resolver(
            "tag:yaml.org,2002:int",
            re.compile(r"^(?:[-+]?[0-9]+|0o[0-7]+|0x[0-9a-fA-F]+)$"),
            list("-+0123456789"),
        )

    _register_scalar_rules(UniqueKeyLoader)
    UniqueKeyLoader.add_constructor(
        "tag:yaml.org,2002:int",
        UniqueKeyLoader.construct_integer,
    )

    @override
    def __init__(
        self,
        settings_cls: type[BaseSettings],
        yaml_file: ConfigFileSourceType | None = None,
        yaml_file_encoding: str | None = None,
        yaml_config_section: str | None = None,
        deep_merge: bool = False,
        _init_state: InitState | None = None,
        *,
        transform: Callable[[JsonDict], JsonDict] | None = None,
        sections: Mapping[Path, tuple[str, ...]] | None = None,
        overlays: Mapping[Path, Path] | None = None,
    ) -> None:
        """Initialize the YAML source with an optional deep merge and transform hook.

        Args:
            settings_cls: The pydantic settings class this source serves.
            yaml_file: Optional YAML file selector forwarded to the base source.
            yaml_file_encoding: Optional file encoding forwarded to the base
                source.
            yaml_config_section: Optional settings section selector forwarded to
                the base source.
            deep_merge: Whether multiple files deep-merge instead of last-wins.
            _init_state: Optional pydantic-settings initialization state.
            transform: Optional callable applied to the fully merged YAML data
                before pydantic validates it.
            sections: Optional nested section each file feeds; a file without
                one keeps its document at the root.
            overlays: Optional base path each file layers over. Files sharing a
                base are one document: the last one to declare a list replaces it.

        """
        self._transform = transform
        self._sections = sections or {}
        self._overlays = overlays or {}
        super().__init__(
            settings_cls,
            yaml_file=yaml_file,
            yaml_file_encoding=yaml_file_encoding,
            yaml_config_section=yaml_config_section,
            deep_merge=deep_merge,
            _init_state=_init_state,
        )

    @override
    def __call__(self) -> JsonDict:
        """Return merged YAML data, applying the transform hook if set."""
        data = super().__call__()
        if self._transform is not None:
            data = self._transform(data)
        return data

    @staticmethod
    def unique_key_load(stream: str | IO[str]) -> JsonValue:
        """Parse safe YAML with unique keys and validate the JSON value boundary.

        Args:
            stream: The YAML text or text stream to parse.

        Returns:
            The parsed JSON-compatible value.

        """
        loader = FlextStrictYamlConfigSource.UniqueKeyLoader(stream)
        try:
            # Validate after YAML finishes constructing aliases and nested values.
            return FlextStrictYamlConfigSource.JSON_VALUE_ADAPTER.validate_python(
                loader.get_single_data(),
                strict=True,
            )
        finally:
            loader.dispose()

    @staticmethod
    @lru_cache(maxsize=256)
    def unique_key_json(text: str) -> str:
        """Parse YAML text once per distinct content and return it as JSON text.

        The pure-Python YAML constructor dominates a config reload, and a test
        or restart re-reads the same unchanged files. Keying on the exact text
        makes staleness impossible, and returning JSON text (not the parsed
        object) hands every caller a fresh mutable value. A rejected document
        raises and is never cached, so duplicate keys stay a loud parse error.

        Args:
            text: The YAML text to parse with the unique-key loader.

        Returns:
            The parsed JSON-compatible value serialized as JSON text.

        """
        return json.dumps(FlextStrictYamlConfigSource.unique_key_load(text))

    @staticmethod
    def unique_key_load_all(stream: str | IO[str]) -> tuple[JsonValue, ...]:
        """Parse every YAML document with the same strict unique-key loader.

        Args:
            stream: The YAML text or text stream to parse.

        Returns:
            Each document's JSON-compatible value, in stream order.

        """
        loader = FlextStrictYamlConfigSource.UniqueKeyLoader(stream)
        try:
            documents: list[JsonValue] = []
            while loader.check_node():
                documents.append(
                    FlextStrictYamlConfigSource.JSON_VALUE_ADAPTER.validate_python(
                        loader.get_data(),
                        strict=True,
                    )
                )
            return tuple(documents)
        finally:
            loader.dispose()

    @override
    def _read_file(self, file_path: Path | Traversable) -> JsonDict:
        """Parse one config file exactly once with strict mapping keys.

        TOML owns temporal scalars: a native date or time keeps its own type
        (ADR-005), because a strict model rejects the ISO text of that value.

        Returns:
            The parsed native mapping.

        Raises:
            TypeError: If the config YAML root is not a mapping.
            ValueError: If the document does not follow its encoding or grammar.
            YAMLError: If the YAML document is malformed or repeats a key.

        """
        try:
            text = file_path.read_text(encoding=self.yaml_file_encoding or "utf-8")
            loaded = (
                tomllib.loads(text)
                if file_path.name.endswith(self.TOML_SUFFIX)
                else json.loads(self.unique_key_json(text))
            )
        except (ValueError, YAMLError) as error:
            error.add_note(f"Configuration source: {file_path}")
            raise
        if loaded is None:
            return {}
        if not isinstance(loaded, dict):
            msg = f"config YAML root must be a mapping: {file_path}"
            raise TypeError(msg)
        return loaded

    @override
    def _read_files(
        self,
        files: PathType | Traversable | Sequence[PathType | Traversable] | None,
        deep_merge: bool = False,
    ) -> JsonDict:
        """Read multiple config files with list-aware deep merge.

        The upstream ``deep_update`` only recurses into dicts; when two files
        declare the same list key (e.g. ``command_rules``), the second file
        *replaces* the first list entirely. This override concatenates lists
        instead, enabling domain-split config files to each contribute rules
        to the same list. Layers of one document replace their lists instead.

        Returns:
            The merged native JSON mapping.

        """
        if files is None:
            return {}
        if isinstance(files, str) or not isinstance(files, _Sequence):
            files = [files]
        merged: JsonDict = {}
        for _path, document in self.read_documents(files):
            if deep_merge:
                merged = self.merge_values(merged, document)
            else:
                merged.update(document)
        return merged

    def read_documents(
        self, files: Sequence[PathType | Traversable]
    ) -> list[tuple[Path, JsonDict]]:
        """Read each file as the document it contributes to the merge.

        A document sits below the section its file feeds, and no longer holds the
        lists a later layer of the same base declares again.

        Returns:
            The existing files with their contributions, in merge order.

        """
        documents: list[tuple[Path, JsonDict]] = []
        for file in files:
            raw_path = _Path(file) if isinstance(file, str) else file
            if not isinstance(raw_path, _Path):
                continue
            file_path = raw_path.expanduser()
            if not file_path.is_file():
                continue
            document: JsonDict = dict(self._read_file(file_path))
            for name in reversed(self._sections.get(raw_path, ())):
                document = {name: document}
            base = self._overlays.get(raw_path)
            if base is not None:
                documents = [
                    (
                        path,
                        self._without_lists(lower, document)
                        if self._overlays.get(path) == base
                        else lower,
                    )
                    for path, lower in documents
                ]
            documents.append((raw_path, document))
        return documents

    @staticmethod
    def _without_lists(
        lower: Mapping[str, JsonValue], upper: Mapping[str, JsonValue]
    ) -> JsonDict:
        """Drop from one layer every list a higher layer declares again.

        Returns:
            The lower document without its replaced lists.

        """
        kept: JsonDict = {}
        for key, value in lower.items():
            above = upper.get(key)
            if isinstance(value, Mapping) and isinstance(above, Mapping):
                kept[key] = FlextStrictYamlConfigSource._without_lists(value, above)
            elif not (isinstance(value, list) and isinstance(above, list)):
                kept[key] = value
        return kept

    @staticmethod
    def merge_values(
        base: Mapping[str, JsonValue],
        updating: Mapping[str, JsonValue],
        *,
        concatenate_lists: bool = True,
    ) -> JsonDict:
        """Deep-merge two config mappings into a new mapping.

        Nested mappings merge recursively; any other value in ``updating``
        replaces the one in ``base``, except that two lists concatenate when
        ``concatenate_lists`` holds (domain-split files contributing to one list).

        Args:
            base: The accumulated mapping so far.
            updating: The mapping merged over ``base``.
            concatenate_lists: Whether two list values concatenate.

        Returns:
            The merged mapping.

        """
        result: JsonDict = dict(base)
        for key, value in updating.items():
            existing = result.get(key)
            if isinstance(existing, Mapping) and isinstance(value, Mapping):
                result[key] = FlextStrictYamlConfigSource.merge_values(
                    existing,
                    value,
                    concatenate_lists=concatenate_lists,
                )
            elif (
                concatenate_lists
                and isinstance(existing, list)
                and isinstance(value, list)
            ):
                result[key] = [*existing, *value]
            else:
                result[key] = value
        return result


__all__ = ("FlextStrictYamlConfigSource",)
