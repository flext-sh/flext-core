"""FlextConstantsValidation - validation and error classification constants.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from enum import StrEnum, unique
from typing import TYPE_CHECKING

from flext_core import FlextLazy
from flext_core._constants import FlextConstantsGuards

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import ClassVar

    from flext_core import p


class FlextConstantsValidation:
    """SSOT for validation thresholds, error codes, and parser tokens."""

    LEVEL_PREFIX_PARTS_COUNT: ClassVar[int] = 4

    @unique
    class ValidationInputKind(StrEnum):
        """Explicit context selecting the textual document grammar."""

        DOCUMENT = "document"

    @unique
    class ErrorCode(StrEnum):
        """Structured error code identifiers for exception classification."""

        VALIDATION_ERROR = "VALIDATION_ERROR"
        TYPE_ERROR = "TYPE_ERROR"
        ATTRIBUTE_ERROR = "ATTRIBUTE_ERROR"
        CONFIG_ERROR = "CONFIG_ERROR"
        GENERIC_ERROR = "GENERIC_ERROR"
        COMMAND_PROCESSING_FAILED = "COMMAND_PROCESSING_FAILED"
        UNKNOWN_ERROR = "UNKNOWN_ERROR"
        SERIALIZATION_ERROR = "SERIALIZATION_ERROR"
        MAP_ERROR = "MAP_ERROR"
        BIND_ERROR = "BIND_ERROR"
        CHAIN_ERROR = "CHAIN_ERROR"
        UNWRAP_ERROR = "UNWRAP_ERROR"
        OPERATION_ERROR = "OPERATION_ERROR"
        SERVICE_ERROR = "SERVICE_ERROR"
        BUSINESS_RULE_VIOLATION = "BUSINESS_RULE_VIOLATION"
        BUSINESS_RULE_ERROR = "BUSINESS_RULE_ERROR"
        NOT_FOUND_ERROR = "NOT_FOUND_ERROR"
        NOT_FOUND = "NOT_FOUND"
        RESOURCE_NOT_FOUND = "RESOURCE_NOT_FOUND"
        ALREADY_EXISTS = "ALREADY_EXISTS"
        COMMAND_BUS_ERROR = "COMMAND_BUS_ERROR"
        COMMAND_HANDLER_NOT_FOUND = "COMMAND_HANDLER_NOT_FOUND"
        DOMAIN_EVENT_ERROR = "DOMAIN_EVENT_ERROR"
        TIMEOUT_ERROR = "TIMEOUT_ERROR"
        PROCESSING_ERROR = "PROCESSING_ERROR"
        CONNECTION_ERROR = "CONNECTION_ERROR"
        CONFIGURATION_ERROR = "CONFIGURATION_ERROR"
        EXTERNAL_SERVICE_ERROR = "EXTERNAL_SERVICE_ERROR"
        PERMISSION_ERROR = "PERMISSION_ERROR"
        AUTHENTICATION_ERROR = "AUTHENTICATION_ERROR"
        AUTHORIZATION_ERROR = "AUTHORIZATION_ERROR"
        EXCEPTION_ERROR = "EXCEPTION_ERROR"
        CRITICAL_ERROR = "CRITICAL_ERROR"

    @unique
    class ErrorType(StrEnum):
        """Structured error categories for validation and runtime failures."""

        VALIDATION = "validation"
        CONFIGURATION = "configuration"
        OPERATION = "operation"
        CONNECTION = "connection"
        TIMEOUT = "timeout"
        AUTHORIZATION = "authorization"
        AUTHENTICATION = "authentication"
        NOT_FOUND = "not_found"
        ATTRIBUTE_ACCESS = "attribute_access"
        CONFLICT = "conflict"
        RATE_LIMIT = "rate_limit"
        CIRCUIT_BREAKER = "circuit_breaker"
        TYPE_ERROR = "type_error"
        VALUE_ERROR = "value_error"
        RUNTIME_ERROR = "runtime_error"
        SYSTEM_ERROR = "system_error"

    @unique
    class FailureLevel(StrEnum):
        """Exception failure levels."""

        STRICT = "strict"
        WARN = "warn"
        PERMISSIVE = "permissive"

    @unique
    class ParserCase(StrEnum):
        """Supported parser normalization cases."""

        LOWER = "lower"
        UPPER = "upper"
        TITLE = "title"

    @unique
    class ParserBooleanToken(StrEnum):
        """Canonical string tokens accepted for boolean coercion."""

        TRUE = "true"
        ONE = "1"
        YES = "yes"
        ON = "on"
        FALSE = "false"
        ZERO = "0"
        NO = "no"
        OFF = "off"

    FAILURE_LEVEL_DEFAULT: ClassVar[FailureLevel] = FailureLevel.PERMISSIVE
    PARSER_BOOLEAN_TRUTHY: ClassVar[frozenset[str]] = frozenset({
        ParserBooleanToken.TRUE.value,
        ParserBooleanToken.ONE.value,
        ParserBooleanToken.YES.value,
        ParserBooleanToken.ON.value,
    })
    PARSER_BOOLEAN_FALSY: ClassVar[frozenset[str]] = frozenset({
        ParserBooleanToken.FALSE.value,
        ParserBooleanToken.ZERO.value,
        ParserBooleanToken.NO.value,
        ParserBooleanToken.OFF.value,
    })

    #: Native rules whose message quotes the input or the text of its exception.
    VALIDATION_RULES_QUOTING_INPUT: ClassVar[frozenset[str]] = frozenset({
        "byte_size_unit",
        "datetime_object_invalid",
        "get_attribute_error",
        "import_error",
        "iteration_error",
        "mapping_type",
        "union_tag_invalid",
        "zoneinfo_str",
    })

    STRING_METHOD_MAP: ClassVar[frozenset[str]] = frozenset({
        "str",
        "dict",
        "list",
        "tuple",
        *FlextConstantsGuards.SEQUENCE_SELECTORS,
        "mapping",
        "list_or_tuple",
        "sized",
        "callable",
        "bytes",
        "int",
        "float",
        "bool",
        "none",
        *FlextConstantsGuards.NON_EMPTY_SELECTORS,
    })

    class _LegacyPredicates(Mapping[str, "Callable[[p.ProtocolGuardInput], bool]"]):
        """Read-only adapter for the former predicate table."""

        def __init__(self, names: frozenset[str]) -> None:
            self.names = names

        def __getitem__(self, key: str) -> Callable[[p.ProtocolGuardInput], bool]:
            if key not in self.names:
                raise KeyError(key)
            match = FlextLazy.deprecated_export(
                "c.STRING_TYPE_PREDICATES", "u.matches_type"
            )
            return lambda value: bool(match(value, key))

        def __iter__(self) -> Iterator[str]:
            return iter(self.names)

        def __len__(self) -> int:
            return len(self.names)

    STRING_TYPE_PREDICATES = _LegacyPredicates(
        STRING_METHOD_MAP - {"dict_non_empty", "list_non_empty"}
    )


__all__: tuple[str, ...] = ("FlextConstantsValidation",)
