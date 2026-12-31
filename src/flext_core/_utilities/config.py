"""FlextUtilitiesConfig - minimal declarative config helpers (ADR-005).

Runtime config primitives for flext-core self-configuration: TOML loading,
strict YAML configuration ingress, deep merge and ``${VAR}`` expansion.
The CLI composes these primitives with template rendering, YAML editing and
schema validation through its own public utilities.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Mapping, MutableSequence
from functools import lru_cache
from typing import TYPE_CHECKING, cast

import yaml
from pydantic import ValidationError
from yaml import CSafeLoader, ScalarNode
from yaml.constructor import ConstructorError, SafeConstructor
from yaml.resolver import BaseResolver

from flext_core import c, r, t
from flext_core._exceptions import FlextExceptionsTemplate
from flext_core._utilities import (
    FlextUtilitiesGuardsTypeCore,
    FlextUtilitiesReliability,
    FlextUtilitiesTypingAdapterJson,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import IO, ClassVar

    from yaml import MappingNode

    from flext_core import p


class FlextUtilitiesConfig:
    """Minimal stdlib-backed config load, merge, and env-override helpers."""

    class Yaml:
        """Owner facade for the yaml primitives config consumers route through.

        Consumer projects reach these primitives through ``u.Yaml`` so no consumer
        module imports yaml directly (transport ownership stays with
        flext-core, ENFORCE-070).
        """

        YAMLError = yaml.YAMLError

        @staticmethod
        def safe_load(stream: str) -> t.JsonValue:
            """Parse a YAML string → validated JSON value.

            Returns:
                The resulting ``t.JsonValue``.

            """
            adapter = FlextUtilitiesTypingAdapterJson.json_value_adapter()
            return adapter.validate_python(yaml.safe_load(stream))

        @staticmethod
        def safe_dump(
            data: t.JsonValue | t.JsonMapping,
            *,
            sort_keys: bool = False,
            indent: int = 2,
            allow_unicode: bool = True,
            default_flow_style: bool = False,
        ) -> str:
            """Serialize a JSON value → YAML string through the libyaml emitter.

            The read path already parses through libyaml; the emit path uses
            the same native safe dumper instead of the pure-Python one.

            Returns:
                The resulting ``str``.

            """
            return yaml.dump(
                data,
                Dumper=yaml.CSafeDumper,
                sort_keys=sort_keys,
                indent=indent,
                allow_unicode=allow_unicode,
                default_flow_style=default_flow_style,
            )

        @staticmethod
        def safe_load_file(path: Path) -> t.JsonValue:
            """Load a YAML file → validated JSON value.

            Returns:
                The resulting ``t.JsonValue``.

            """
            adapter = FlextUtilitiesTypingAdapterJson.json_value_adapter()
            with path.open(encoding="utf-8") as fh:
                return adapter.validate_python(yaml.safe_load(fh))

        JSON_VALUE_ADAPTER: ClassVar[t.TypeAdapter[t.JsonValue]] = (
            FlextUtilitiesTypingAdapterJson.json_value_adapter()
        )
        """Adapter validating every loaded YAML document; built once per process."""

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
            ) -> t.JsonDict:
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
                    "t.JsonDict",
                    SafeConstructor.construct_mapping(loader, node, deep=deep),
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
        UniqueKeyLoader.yaml_implicit_resolvers = (
            CSafeLoader.yaml_implicit_resolvers.copy()
        )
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

        @staticmethod
        def unique_key_load(stream: str | IO[str]) -> t.JsonValue:
            """Parse safe YAML with unique keys and validate the JSON value boundary.

            Args:
                stream: The YAML text or text stream to parse.

            Returns:
                The parsed JSON-compatible value.

            """
            loader = FlextUtilitiesConfig.Yaml.UniqueKeyLoader(stream)
            try:
                # Validate after YAML finishes constructing aliases and nested values.
                return FlextUtilitiesConfig.Yaml.JSON_VALUE_ADAPTER.validate_python(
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
            return json.dumps(FlextUtilitiesConfig.Yaml.unique_key_load(text))

        @staticmethod
        def load_documents(stream: str | IO[str]) -> tuple[t.JsonValue, ...]:
            """Parse every YAML document with the same strict unique-key loader.

            Args:
                stream: The YAML text or text stream to parse.

            Returns:
                Each document's JSON-compatible value, in stream order.

            """
            loader = FlextUtilitiesConfig.Yaml.UniqueKeyLoader(stream)
            try:
                documents: list[t.JsonValue] = []
                while loader.check_node():
                    documents.append(
                        FlextUtilitiesConfig.Yaml.JSON_VALUE_ADAPTER.validate_python(
                            loader.get_data(),
                            strict=True,
                        )
                    )
                return tuple(documents)
            finally:
                loader.dispose()

        @staticmethod
        def unique_key_load_all(
            text: str,
        ) -> p.Result[tuple[t.JsonValue, ...]]:
            """Read every YAML document through the strict loader → ``r[...]``.

            The one-way read path: YAML 1.2 scalars, unique keys, libyaml
            parsing. Formatting-preserving writes keep their round-trip engine.

            Returns:
                Every document in stream order, or the first parse failure.

            """
            result = r[tuple[t.JsonValue, ...]]
            try:
                return result.ok(FlextUtilitiesConfig.Yaml.load_documents(text))
            except yaml.YAMLError as exc:
                return result.fail(f"YAML parse error: {exc}", exception=exc)
            except ValidationError as exc:
                reason = FlextExceptionsTemplate.error_text(exc)
                return result.fail(
                    f"YAML value is not JSON-compatible: {reason}", exception=exc
                )

        @staticmethod
        def yaml_safe_load(path: Path) -> p.Result[t.JsonMapping]:
            """Load a YAML file → ``r[JsonMapping]``.

            Returns:
                The resulting ``p.Result[t.JsonMapping]``.

            """
            if not path.is_file():
                return r[t.JsonMapping].fail(
                    f"YAML file not found: {path}",
                )
            try:
                loaded = FlextUtilitiesConfig.Yaml.safe_load_file(path)
            except yaml.YAMLError as exc:
                return r[t.JsonMapping].fail(
                    f"YAML parse error: {exc}",
                    exception=exc,
                )
            except OSError as exc:
                return r[t.JsonMapping].fail(
                    f"YAML read error: {exc}",
                    exception=exc,
                )
            except ValidationError as exc:
                reason = FlextExceptionsTemplate.error_text(exc)
                return r[t.JsonMapping].fail(
                    f"YAML value is not JSON-compatible: {path}: {reason}",
                    exception=exc,
                )
            if not isinstance(loaded, Mapping):
                return r[t.JsonMapping].fail(
                    f"YAML top level is not a mapping: {path}",
                )
            return r[t.JsonMapping].ok(loaded)

        @staticmethod
        def yaml_dump(
            path: Path,
            data: t.JsonMapping,
            *,
            sort_keys: bool = False,
            indent: int = 2,
        ) -> p.Result[bool]:
            """Write a payload as YAML file → ``r[bool]``.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                validated = FlextUtilitiesConfig.Yaml.safe_dump(
                    data,
                    sort_keys=sort_keys,
                    indent=indent,
                )
                with path.open("w", encoding="utf-8") as fh:
                    fh.write(validated)
                return r[bool].ok(value=True)
            except OSError as exc:
                return r[bool].fail(f"YAML write error: {exc}", exception=exc)

    _EXPAND_PATTERN: ClassVar[t.RegexPattern] = re.compile(
        r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^{}]*))?\}",
    )

    @staticmethod
    def _expand_one(match: t.RegexMatch, env: Mapping[str, str]) -> str:
        """Resolve one ``${VAR}`` / ``${VAR:-default}`` match against ``env``.

        Returns:
            The resulting ``str``.

        """
        name = match.group("name")
        if name in env:
            return env[name]
        default = match.group("default")
        return default if default is not None else ""

    @staticmethod
    def _expand_str(value: str, env: Mapping[str, str]) -> str:
        """Expand innermost ``${...}`` repeatedly so nested defaults resolve.

        Returns:
            The resulting ``str``.

        """
        current = value

        def _expand_match(match: t.RegexMatch) -> str:
            return FlextUtilitiesConfig._expand_one(match, env)

        for _ in range(c.CONFIG_EXPAND_MAX_PASSES):
            expanded = FlextUtilitiesConfig._EXPAND_PATTERN.sub(_expand_match, current)
            if expanded == current:
                return expanded
            current = expanded
        return current

    @staticmethod
    def config_load(path: Path) -> p.Result[t.JsonMapping]:
        """Load and parse a TOML config source into a validated mapping.

        Fail-closed: a missing file, parse error, or non-mapping top level is a
        failed ``r[T]``, never a raised exception escaping ``config_load``.

        Returns:
            The resulting ``p.Result[t.JsonMapping]``.

        """
        if not path.is_file():
            return r[t.JsonMapping].fail(
                f"{c.ERR_CONFIG_READ_FAILED}: {path}",
            )
        parsed = FlextUtilitiesReliability.try_(
            lambda: tomllib.loads(
                path.read_text(encoding=c.CONFIG_DEFAULT_ENCODING),
            ),
            catch=(OSError, tomllib.TOMLDecodeError),
            op_name="config_load",
        )
        if parsed.failure:
            return r[t.JsonMapping].from_failure(parsed)
        payload = parsed.value
        if not FlextUtilitiesGuardsTypeCore.mapping(payload):
            return r[t.JsonMapping].fail(
                f"{c.ERR_CONFIG_NOT_MAPPING}: {path}",
            )
        return r[t.JsonMapping].ok(payload)

    @staticmethod
    def merge_values(
        base: Mapping[str, t.JsonValue],
        updating: Mapping[str, t.JsonValue],
        *,
        concatenate_lists: bool = True,
    ) -> t.JsonDict:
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
        result: t.JsonDict = dict(base)
        for key, value in updating.items():
            existing = result.get(key)
            if isinstance(existing, Mapping) and isinstance(value, Mapping):
                result[key] = FlextUtilitiesConfig.merge_values(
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

    @staticmethod
    def config_merge(
        base: t.JsonMapping,
        override: t.JsonMapping,
    ) -> t.JsonDict:
        """Deep-merge ``override`` onto ``base``; ``override`` values replace lists.

        Returns:
            The merged mapping.

        """
        return FlextUtilitiesConfig.merge_values(
            base, override, concatenate_lists=False
        )

    @staticmethod
    def config_env_override(value: t.JsonValue, env: Mapping[str, str]) -> t.JsonValue:
        """Expand ``${VAR}`` / ``${VAR:-default}`` placeholders in string leaves.

        Recurses through mappings and sequences; non-string leaves pass through
        unchanged. ``${VAR}`` resolves to ``env[VAR]`` or ``""`` when absent;
        ``${VAR:-default}`` resolves to ``env[VAR]`` or ``default`` when absent.

        Returns:
            The resulting ``t.JsonValue``.

        """
        if isinstance(value, str):
            return FlextUtilitiesConfig._expand_str(value, env)
        if isinstance(value, Mapping):
            return {
                key: FlextUtilitiesConfig.config_env_override(item, env)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [
                FlextUtilitiesConfig.config_env_override(item, env) for item in value
            ]
        return value


__all__: MutableSequence[str] = ["FlextUtilitiesConfig"]
