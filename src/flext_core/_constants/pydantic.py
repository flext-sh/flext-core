"""Pydantic v2 constants and exceptions exported via FlextConstants.

Including: ValidationError, sentinels, deprecations. Model configuration
types live on the models facade (``m.ConfigDict``) and the package lazy entry
(``FlextSettingsConfig``).

Architecture: Abstraction boundary - constants layer

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING

from pydantic.errors import (
    PydanticErrorCodes,
    PydanticForbiddenQualifier,
    PydanticImportError,
    PydanticInvalidForJsonSchema,
    PydanticSchemaGenerationError,
    PydanticUndefinedAnnotation,
    PydanticUserError,
)
from pydantic.version import VERSION
from pydantic.warnings import (
    PydanticDeprecatedSince20,
    PydanticDeprecatedSince26,
    PydanticDeprecatedSince29,
    PydanticDeprecatedSince210,
    PydanticDeprecatedSince211,
    PydanticDeprecatedSince212,
    PydanticDeprecationWarning,
    PydanticExperimentalWarning,
    UnsupportedFieldAttributeWarning,
)
from pydantic_core import (
    MISSING,
    PydanticCustomError,
    PydanticKnownError,
    PydanticOmit,
    PydanticSerializationError,
    PydanticSerializationUnexpectedValue,
    PydanticUndefined,
    PydanticUndefinedType,
    PydanticUseDefault,
    SchemaError,
    ValidationError,
    ValidationError as CoreValidationError,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import ClassVar


class FlextConstantsPydantic:
    """Exceptions and constants: ValidationError, warnings, sentinels.

    **NEVER import pydantic directly outside flext-core/src/.**
    Use c.* instead.
    """

    # Exceptions (pydantic v2)
    ValidationError = ValidationError
    PydanticImportError = PydanticImportError
    PydanticSchemaGenerationError = PydanticSchemaGenerationError
    PydanticUserError = PydanticUserError
    PydanticInvalidForJsonSchema = PydanticInvalidForJsonSchema
    PydanticUndefinedAnnotation = PydanticUndefinedAnnotation
    PydanticForbiddenQualifier = PydanticForbiddenQualifier

    # Warnings
    PydanticDeprecationWarning = PydanticDeprecationWarning
    PydanticExperimentalWarning = PydanticExperimentalWarning
    UnsupportedFieldAttributeWarning = UnsupportedFieldAttributeWarning

    # Deprecation markers
    PydanticDeprecatedSince20 = PydanticDeprecatedSince20
    PydanticDeprecatedSince26 = PydanticDeprecatedSince26
    PydanticDeprecatedSince29 = PydanticDeprecatedSince29
    PydanticDeprecatedSince210 = PydanticDeprecatedSince210
    PydanticDeprecatedSince211 = PydanticDeprecatedSince211
    PydanticDeprecatedSince212 = PydanticDeprecatedSince212

    # Error information
    PydanticErrorCodes = PydanticErrorCodes

    # pydantic_core exceptions
    SchemaError = SchemaError
    PydanticCustomError = PydanticCustomError
    PydanticKnownError = PydanticKnownError
    PydanticSerializationError = PydanticSerializationError
    PydanticSerializationUnexpectedValue = PydanticSerializationUnexpectedValue
    CoreValidationError = CoreValidationError

    # pydantic_core sentinels and special values
    MISSING = MISSING
    PYDANTIC_UNDEFINED = PydanticUndefined
    PydanticUndefinedType = PydanticUndefinedType
    PydanticUseDefault = PydanticUseDefault
    PydanticOmit = PydanticOmit

    # Version
    VERSION = VERSION

    # Empty collection defaults (``m.empty``). A collection contract's JSON
    # schema ``type`` selects the empty JSON document pydantic validates into
    # the contract's canonical empty value, so a field default always equals
    # what the same contract yields from a real empty input.
    JSON_SCHEMA_TYPE_KEY: ClassVar[str] = "type"
    JSON_SCHEMA_PROPERTIES_KEY: ClassVar[str] = "properties"
    EMPTY_COLLECTION_JSON_SEEDS: ClassVar[Mapping[str, bytes]] = MappingProxyType({
        "object": b"{}",
        "array": b"[]",
    })


__all__: tuple[str, ...] = ("FlextConstantsPydantic",)
