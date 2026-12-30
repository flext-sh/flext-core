"""FlextSettings — flat, self-contained settings foundation (layer-0 SSOT).

ONE base class, no MRO field-mixins and no composed facade imports. Its directory
contract lives in the layer-zero ``FlextSettingsDirectories`` it extends. Override
annotations use the lower settings protocol owner. ``FlextSettings`` carries the
per-class singleton lifecycle, the canonical helper API (``fetch_global``/``clone``/
``update_global``/``reload_global``/``reset_for_testing``/``resolve_env_file``),
the namespace registry, and the five universal runtime fields every FLEXT app shares.

Canonical usage — always this shape:

    from flext_core import FlextSettings, m

    class FlextXSettings(FlextSettings):
        my_field: str = "default"

    # Resolve settings via module __getattr__ on the first public read.

Then ``from flext_x import settings`` and use it directly (``settings.debug``,
``settings.my_field``, ``settings.Cli`` via the namespace registry). The root
package exports its own ``settings`` singleton the same way.

The global lifecycle alone publishes a singleton; direct construction creates
an isolated instance. Once published, each concrete class keeps that root identity.
Updates, reloads and test resets validate detached candidates before publishing
their state in place, so already-imported handles remain live even after source
repoints. Only the composition root reloads; a service works on a ``clone``. A field
that needs a new process is declared with the native ``Field(frozen=True)``.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Generator, Iterator, Mapping, MutableMapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from datetime import date, datetime
from decimal import Decimal
from functools import singledispatchmethod
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, ClassVar, Protocol, Self

from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    Field,
    JsonValue,
    SecretBytes,
    SecretStr,
    model_validator,
)
from pydantic_core import PydanticUndefined, PydanticUndefinedType
from pydantic_settings import (
    InitSettingsSource,
    PydanticBaseSettingsSource as _PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from flext_core import FlextSettingsDirectories, r
from flext_core._constants import FlextConstantsLogging, FlextConstantsSettings

if TYPE_CHECKING:
    from typing import Unpack

    from pydantic import ConfigDict

    from flext_core import p


PydanticBaseSettingsSource = _PydanticBaseSettingsSource
"""Source interface for Pydantic custom settings loaders.

Re-exported for layer-0 parity.
"""


class FlextSettings(FlextSettingsDirectories):
    """Single settings base: singleton + helper API + registry + universal fields.

    Every project subclasses this directly and exports its own
    ``settings`` singleton through module ``__getattr__``.
    """

    @staticmethod
    def _resolve_env_file(env_var: str, namespace: str | None = None) -> str:
        """Resolve dotenv input before the settings class configuration is built.

        The file comes only from an explicit ``FLEXT_ENV_FILE`` or from the
        declared scoped ``.env.flext-<namespace>``. There is no
        ``Path.cwd()/.env`` fallback: an implicit working-directory dotenv is
        a secret-echo channel (a ``ValidationError`` would render its values).

        Returns:
            The dotenv file path selected for this settings class; an empty
            string means no dotenv file is read.

        """
        custom_env_file = os.environ.get(env_var)
        if custom_env_file:
            custom_path = Path(custom_env_file)
            if custom_path.exists():
                return str(custom_path.resolve())
            return custom_env_file
        if namespace:
            scoped = f".env.flext-{namespace}"
            scoped_path = Path.cwd() / scoped
            if scoped_path.exists():
                return str(scoped_path.resolve())
            return scoped
        return ""

    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(
        env_prefix=FlextSettingsDirectories.ENV_PREFIX,
        env_nested_delimiter="__",
        env_file=_resolve_env_file(FlextConstantsSettings.ENV_FILE_ENV_VAR),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        validate_assignment=True,
        hide_input_in_errors=True,
    )

    @staticmethod
    def resolve_env_file(namespace: str | None = None) -> str:
        """Resolve the effective ``.env`` path honouring ``FLEXT_ENV_FILE``.

        Settings-layer canonical owner; the former utility duplicate was
        removed (chain law: ``c`` consumes ``settings``, never the reverse).

        Returns:
            The resulting ``str``; empty when no dotenv source is declared.

        """
        return FlextSettings._resolve_env_file(
            FlextConstantsSettings.ENV_FILE_ENV_VAR, namespace
        )

    debug: Annotated[
        bool, Field(description=FlextConstantsSettings.DEBUG_MODE_DESCRIPTION)
    ] = False
    trace: Annotated[
        bool, Field(description=FlextConstantsSettings.TRACE_MODE_DESCRIPTION)
    ] = False
    log_level: str = Field(
        default="INFO", description=FlextConstantsSettings.LOG_LEVEL_DESCRIPTION
    )
    logging_profile: FlextConstantsLogging.LoggingProfile = Field(
        default=FlextConstantsLogging.LoggingProfile.CONSOLE,
        description="Diagnostic output presentation",
    )
    timezone: Annotated[
        str,
        Field(description="IANA timezone for datetime operations"),
    ] = "UTC"
    async_logging: Annotated[
        bool,
        Field(description="Enable asynchronous buffered logging"),
    ] = True

    _lock: ClassVar[threading.RLock] = threading.RLock()
    _instance: ClassVar[Self | None] = None

    type _FieldValue = (
        BaseModel
        | JsonValue
        | Path
        | datetime
        | date
        | Decimal
        | bytes
        | SecretStr
        | SecretBytes
        | Mapping[str, JsonValue]
        | tuple[JsonValue, ...]
    )

    class _ModelValue(Protocol):
        """Native model operations accepted at the layer-zero settings boundary."""

        def model_dump(
            self,
            *,
            mode: str = "python",
            exclude: set[str] | None = None,
            by_alias: bool | None = None,
            exclude_defaults: bool = False,
            exclude_none: bool = False,
        ) -> Mapping[str, FlextSettings._FieldValue]:
            """Expose model data without requiring an upper-layer facade import."""
            ...

        def model_copy(self, *, deep: bool = False) -> Self:
            """Copy a model while retaining its declared concrete type."""
            ...

    type _OverrideValue = (
        FlextSettings._FieldValue | FlextSettings._ModelValue | Sequence[JsonValue]
    )

    def __init_subclass__(cls, **kwargs: Unpack[ConfigDict]) -> None:
        """Give every concrete subclass its own isolated singleton slot."""
        super().__init_subclass__(**kwargs)
        cls._instance = None

    @classmethod
    @contextmanager
    def singleton_disabled(cls) -> Generator[None]:
        """Serialize isolated construction for existing snapshot consumers.

        Construction itself never publishes; the global lifecycle owns the root.
        """
        with cls._lock:
            yield

    @classmethod
    def _load_sources(cls, **overrides: FlextSettings._OverrideValue) -> Self:
        """Validate sources and overrides together, without publishing defaults.

        Returns:
            A settings instance validated from every source and override.

        """
        env_file = (
            cls.resolve_env_file()
            if FlextConstantsSettings.ENV_FILE_ENV_VAR in os.environ
            else cls.model_config.get("env_file")
        )
        sources, init_kwargs = cls._settings_init_sources(
            _env_file=env_file, _init_kwargs={}
        )
        source_values = cls._settings_build_values(sources, init_kwargs)
        values = cls._field_input(cls, source_values)
        # Reuse the native source merger without serializing model-valued input.
        combined = cls._settings_build_values(
            (
                InitSettingsSource(
                    cls, overrides, nested_model_default_partial_update=False
                ),
                InitSettingsSource(
                    cls, dict(values), nested_model_default_partial_update=False
                ),
            ),
            {},
        )
        values = cls._field_input(cls, combined)
        # Allocation alone neither initializes nor publishes the model. Pydantic
        # receives the complete input once, including required override-only fields.
        return cls._validate_candidate(cls.__new__(cls), deepcopy(values))

    @classmethod
    def _field_input(
        cls,
        model_type: type[BaseModel],
        source_values: Mapping[str, FlextSettings._FieldValue],
    ) -> MutableMapping[str, FlextSettings._FieldValue]:
        """Resolve native validation aliases into complete field-name input.

        Returns:
            The source values keyed by field name.

        """
        # Native sources may use validation aliases. Resolve those before applying
        # the owner's field-name overrides, including aliases with shared paths.
        field_values = {
            name: source_values[name]
            for name in model_type.model_fields
            if name in source_values
        }
        consumed: set[str] = set(field_values)
        for name, field in model_type.model_fields.items():
            alias = (
                field.validation_alias
                if model_type.model_config.get("validate_by_alias", True)
                else None
            )
            aliases = alias.choices if isinstance(alias, AliasChoices) else (alias,)
            for candidate_alias in aliases:
                if candidate_alias is None:
                    continue
                path = (
                    AliasPath(candidate_alias)
                    if isinstance(candidate_alias, str)
                    else candidate_alias
                )
                root = path.path[0]
                if not isinstance(root, str):
                    continue
                value = cls._alias_path_value(
                    source_values.get(root, PydanticUndefined), path.path[1:]
                )
                if not isinstance(value, PydanticUndefinedType):
                    field_values[name] = value
                    consumed.add(root)
                    break
        values = {
            key: value for key, value in source_values.items() if key not in consumed
        }
        values.update(field_values)
        return values

    @staticmethod
    def _alias_path_value(
        value: FlextSettings._FieldValue | PydanticUndefinedType,
        keys: Sequence[str | int],
    ) -> FlextSettings._FieldValue | PydanticUndefinedType:
        """Follow the remaining segments of one validation-alias path.

        Mapping segments select by key; integer segments index sequences within
        bounds. Any other step leaves the alias unresolved.

        Returns:
            The value the path reaches, or ``PydanticUndefined`` when it is absent.

        """
        for key in keys:
            if isinstance(value, Mapping):
                value = next(
                    (item for name, item in value.items() if name == key),
                    PydanticUndefined,
                )
            elif (
                isinstance(value, (list, tuple, bytes))
                and isinstance(key, int)
                and -len(value) <= key < len(value)
            ):
                value = value[key]
            else:
                return PydanticUndefined
        return value

    @classmethod
    def _validate_candidate[ModelT: BaseModel, ValueT](
        cls, candidate: ModelT, values: Mapping[str, ValueT]
    ) -> ModelT:
        """Validate detached stored state, never a presentation serialization.

        Returns:
            A validated copy of the candidate carrying the given values.

        """
        validated = {
            name: cls._validate_nested(value) for name, value in values.items()
        }
        candidate.__pydantic_validator__.validate_python(
            validated, self_instance=candidate, by_name=True
        )
        return candidate

    @singledispatchmethod
    @classmethod
    def _validate_nested[ValueT](cls, value: ValueT) -> ValueT:
        """Keep arbitrary native leaves intact while dispatching stored models.

        Returns:
            The value itself, unchanged.

        """
        return value

    @_validate_nested.register(BaseModel)
    @classmethod
    def _validate_model[ModelT: BaseModel](cls, value: ModelT) -> ModelT:
        """Validate a copy so a model resident in a hashed container stays intact.

        Returns:
            The validated deep copy of the model.

        """
        copied = value.model_copy(deep=True)
        model_type: type[BaseModel] = copied.__class__
        values = {
            name: stored
            for name, stored in copied.__dict__.items()
            if name in model_type.model_fields
        }
        values.update(copied.model_extra or {})
        return cls._validate_candidate(copied, values)

    @_validate_nested.register(Mapping)
    @_validate_nested.register(list)
    @_validate_nested.register(tuple)
    @_validate_nested.register(set)
    @_validate_nested.register(frozenset)
    @classmethod
    def _validate_collection[KeyT, ValueT](
        cls,
        value: Mapping[KeyT, ValueT]
        | list[ValueT]
        | tuple[ValueT, ...]
        | set[ValueT]
        | frozenset[ValueT],
    ) -> (
        Mapping[KeyT, ValueT]
        | list[ValueT]
        | tuple[ValueT, ...]
        | set[ValueT]
        | frozenset[ValueT]
    ):
        """Rebuild containers from validated copies without mutating resident keys.

        Returns:
            A new container of the same kind holding validated copies.

        """
        if isinstance(value, Mapping):
            return {
                cls._validate_nested(key): cls._validate_nested(nested)
                for key, nested in value.items()
            }
        nested_values = (cls._validate_nested(nested) for nested in value)
        if isinstance(value, list):
            return list(nested_values)
        if isinstance(value, tuple):
            return tuple(nested_values)
        if isinstance(value, set):
            return set(nested_values)
        return frozenset(nested_values)

    @classmethod
    def fetch_global(cls, *, overrides: Mapping[str, JsonValue] | None = None) -> Self:
        """Return the shared per-class singleton (lazy, thread-safe).

        With ``overrides`` return an isolated clone; the singleton is not
        mutated (use ``update_global`` for that).

        Returns:
            The shared per-class singleton (lazy, thread-safe).

        """
        with cls._lock:
            instance = cls._instance
            if overrides is not None:
                cls._validate_overrides(**overrides)
                if instance is None:
                    return cls._load_sources(**overrides)
                return instance.clone(**overrides)
            if instance is None:
                instance = cls._load_sources()
                cls._instance = instance
            return instance

    @classmethod
    def _merge_overrides[ValueT](
        cls,
        current: Mapping[str, ValueT],
        **overrides: FlextSettings._OverrideValue,
    ) -> MutableMapping[str, FlextSettings._OverrideValue]:
        """Merge partial nested-model overrides onto the current state.

        Returns:
            The resulting mapping of the merged override values.

        """
        cls._validate_overrides(**overrides)
        merged: MutableMapping[str, FlextSettings._OverrideValue] = {}
        for field_name, override_value in overrides.items():
            current_value = current.get(field_name)
            if isinstance(current_value, BaseModel) and isinstance(
                override_value,
                Mapping,
            ):
                current_model: BaseModel = current_value
                model_type: type[BaseModel] = current_model.__class__
                computed = set(model_type.model_computed_fields)
                stored = {
                    name: value
                    for name, value in current_model.__dict__.items()
                    if name in model_type.model_fields
                }
                stored.update(current_model.model_extra or {})
                stored.update({
                    k: v for k, v in override_value.items() if k not in computed
                })
                merged[field_name] = cls._validate_candidate(
                    current_model.model_copy(deep=True),
                    deepcopy(cls._field_input(model_type, stored)),
                )
                continue
            merged[field_name] = override_value
        return merged

    def clone(self, **overrides: FlextSettings._OverrideValue) -> Self:
        """Deep copy with optional field overrides + re-validation.

        Returns:
            The resulting ``Self``.

        """
        with self.__class__.singleton_disabled():
            if not overrides:
                return self.model_copy(deep=True)
            copied = self.model_copy(deep=True)
            values = {
                name: stored
                for name, stored in copied.__dict__.items()
                if name in type(copied).model_fields
            }
            values.update(copied.model_extra or {})
            values.update(deepcopy(self._merge_overrides(values, **overrides)))
            return self._validate_candidate(copied, values)

    @classmethod
    def update_global(cls, **overrides: FlextSettings._OverrideValue) -> Self:
        """Validate an isolated candidate, then publish into the stable root.

        Returns:
            The resulting ``Self``.

        """
        with cls._lock:
            cls._validate_overrides(**overrides)
            current = cls._instance
            if current is None:
                return cls._publish(cls._load_sources(**overrides))
            if overrides:
                cls._publish(current.clone(**overrides))
            return current

    @classmethod
    def _publish(cls, validated: Self) -> Self:
        """Move validated state into the root readers hold, or make it the root.

        Returns:
            The published root.

        """
        current = cls._instance
        if current is None:
            cls._instance = validated
            return validated
        current.__setstate__(validated.__getstate__())
        return current

    @classmethod
    def reload_global(cls) -> p.Result[Self]:
        """Read every source again into the published root, or change nothing.

        For the composition root of a long-running process, which alone decides
        when: a library never calls it and a service works on a ``clone``. Values
        applied by ``update_global`` give way to the sources.

        Returns:
            The root with its new state; or a failure that names the invalid or
            fixed fields without their values, with the previous state intact.

        """
        return r.create_from_callable(cls._reload_sources)

    @classmethod
    def _reload_sources(cls) -> Self:
        """Validate the sources and publish them unless a fixed field changes.

        Returns:
            The published root.

        Raises:
            ValueError: If a field declared ``frozen`` would change.

        """
        with cls._lock:
            validated = cls._load_sources()
            if cls._instance is not None and (
                fixed := ", ".join(cls._fixed_changes(cls._instance, validated))
            ):
                msg = f"Fixed settings of {cls.__name__} need a new process: {fixed}"
                raise ValueError(msg)
            return cls._publish(validated)

    @classmethod
    def _fixed_changes(cls, current: BaseModel, validated: BaseModel) -> Iterator[str]:
        """Find the fields declared ``frozen`` that differ, at any depth.

        Yields:
            The dotted path of each changed field.

        """
        for name, field in type(current).model_fields.items():
            before, after = getattr(current, name), getattr(validated, name)
            if field.frozen and before != after:
                yield name
            elif isinstance(before, BaseModel) and isinstance(after, BaseModel):
                yield from (
                    f"{name}.{path}" for path in cls._fixed_changes(before, after)
                )

    @classmethod
    def _validate_overrides(cls, **overrides: FlextSettings._OverrideValue) -> None:
        """Reject override keys that are not declared model fields.

        Raises:
            ValueError: If Unknown settings override(s) for.

        """
        unknown = sorted(set(overrides) - set(cls.model_fields))
        if unknown:
            msg = (
                f"Unknown settings override(s) for {cls.__name__}: {', '.join(unknown)}"
            )
            raise ValueError(msg)

    @classmethod
    def reset_for_testing(cls) -> None:
        """Reload sources into a published root; leave an unused class lazy.

        Stands for a new process, so a field declared ``frozen`` may change.
        Repoint the real environment before calling and restore it before calling
        again. Validation failure leaves the published state and reference intact.
        """
        with cls._lock:
            if cls._instance is not None:
                cls._publish(cls._load_sources())

    @model_validator(mode="after")
    def _validate_logging(self) -> Self:
        """Validate severity without logging or importing higher-layer utilities.

        Returns:
            Self: The validated settings instance.

        Raises:
            ValueError: If the log level is invalid.

        """
        number = logging.getLevelNamesMapping().get(self.log_level.strip().upper())
        if number is None or number < logging.DEBUG:
            msg = f"Invalid log level: {self.log_level}"
            raise ValueError(msg)
        return self


settings: FlextSettings
"""The process-wide validated settings singleton; resolved on first read."""


def __getattr__(name: str) -> FlextSettings:
    """Resolve the settings singleton only when it is read.

    Returns:
        The validated process-wide singleton.

    Raises:
        AttributeError: For any other name.

    """
    if name == "settings":
        return FlextSettings.fetch_global()
    raise AttributeError(name)


__all__: list[str] = [
    "FlextSettings",
    "PydanticBaseSettingsSource",
    "settings",
]
