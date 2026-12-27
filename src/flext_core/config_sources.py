"""Strict YAML and TOML config sources for the Flext config/settings layer.

Public home of ``FlextStrictYamlConfigSource`` (ADR-018: root-facade exports of
private root modules must follow the module suffix contract; a source class
has no ``Config``/``Settings`` suffix, so it lives in a public owner module).
The settings source delegates YAML parsing and mapping merge to the core
configuration utilities.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Callable, Mapping, Sequence, Sequence as _Sequence
from importlib.resources.abc import Traversable
from pathlib import Path, Path as _Path
from typing import ClassVar, override

from pydantic import JsonValue
from pydantic.config import JsonDict
from pydantic_settings import BaseSettings, YamlConfigSettingsSource
from pydantic_settings.sources import ConfigFileSourceType, PathType
from pydantic_settings.sources.utils import InitState
from yaml import YAMLError

from flext_core._utilities import FlextUtilitiesConfig


class FlextStrictYamlConfigSource(YamlConfigSettingsSource):
    """Pydantic settings source backed by the unique-key safe loader.

    Accepts an optional ``transform`` callable applied to the fully merged
    YAML data before pydantic validates it. Subclasses of ``FlextConfig``
    use this to apply env-expansion, filtering, or section reshaping without
    reinstantiating the source or overriding ``settings_customise_sources``.
    """

    TOML_SUFFIX: ClassVar[str] = ".toml"
    """Suffix selecting the native TOML grammar instead of the YAML one."""

    UniqueKeyLoader = FlextUtilitiesConfig.Yaml.UniqueKeyLoader
    JSON_VALUE_ADAPTER = FlextUtilitiesConfig.Yaml.JSON_VALUE_ADAPTER
    unique_key_load = staticmethod(FlextUtilitiesConfig.Yaml.unique_key_load)
    unique_key_json = staticmethod(FlextUtilitiesConfig.Yaml.unique_key_json)
    unique_key_load_all = staticmethod(FlextUtilitiesConfig.Yaml.load_documents)
    merge_values = staticmethod(FlextUtilitiesConfig.merge_values)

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


__all__ = ("FlextStrictYamlConfigSource",)
