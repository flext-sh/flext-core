"""FlextConstantsMixins - mixin and handler support constants.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from enum import StrEnum, unique
from typing import ClassVar


class FlextConstantsMixins:
    """SSOT for mixin/handler decorator support constants."""

    FIELD_ID: ClassVar[str] = "unique_id"
    FIELD_STATUS: ClassVar[str] = "status"
    FIELD_METADATA: ClassVar[str] = "metadata"
    FIELD_ATTRIBUTES: ClassVar[str] = "attributes"
    FIELD_CONTEXT: ClassVar[str] = "context"
    FIELD_HANDLER_MODE: ClassVar[str] = "handler_mode"

    IDENTIFIER_UNKNOWN: ClassVar[str] = "unknown"
    DEFAULT_MAX_WORKERS: ClassVar[int] = 4

    HANDLER_ATTR: ClassVar[str] = "_flext_handler_config_"
    FACTORY_ATTR: ClassVar[str] = "_flext_factory_config_"
    # The decorators the service listing classifies, as ``(origin, name)``:
    # ``origin`` is the module a bare name is imported from (``builtins`` for
    # a name its module never binds) or the origin of an attribute
    # decorator's head. A decorator matching no pair cannot be listed.
    # Operation-declaring (ADR-028 D20 item 7): only a public ``def`` carrying
    # one of these is an operation; they attach metadata and keep the function.
    OPERATION_DECORATORS: ClassVar[frozenset[tuple[str, str]]] = frozenset({
        ("FlextHandlers", "handler"),
        ("FlextHandlers", "query"),
    })
    # Transparent: the result is still the plain function and declares nothing.
    TRANSPARENT_DECORATORS: ClassVar[frozenset[tuple[str, str]]] = frozenset({
        ("typing", "override"),
        ("typing_extensions", "override"),
    })
    # Non-operation: the decorated method is no service operation.
    NON_OPERATION_DECORATORS: ClassVar[frozenset[tuple[str, str]]] = frozenset({
        ("builtins", "property"),
        ("builtins", "classmethod"),
        ("builtins", "staticmethod"),
        *(
            ("functools", name)
            for name in (
                "cache",
                "lru_cache",
                "cached_property",
                "singledispatchmethod",
                "partialmethod",
            )
        ),
        *(
            (owner, name)
            for owner in ("FlextModelsPydantic", "FlextModels", "pydantic")
            for name in (
                "computed_field",
                "field_validator",
                "model_validator",
                "field_serializer",
                "model_serializer",
            )
        ),
    })

    @unique
    class RegistrationScope(StrEnum):
        """Plugin registration scopes for registry operations."""

        INSTANCE = "instance"
        CLASS = "class"

    @unique
    class MethodName(StrEnum):
        """Standard method names used in handler and mixin resolution."""

        HANDLE = "handle"
        PROCESS = "process"
        EXECUTE = "execute"
        PROCESS_COMMAND = "process_command"
        VALIDATE = "validate"


__all__: tuple[str, ...] = ("FlextConstantsMixins",)
