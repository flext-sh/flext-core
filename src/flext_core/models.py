# AUTO-GENERATED FILE — Regenerate with: make check
"""DDD base models with Pydantic v2 validation and dispatcher-first CQRS.

Expose ``FlextModels`` as the façade for entities, value objects, aggregates,
commands, queries, and domain events that integrate directly with the
dispatcher-driven CQRS layer. Concrete implementations live in the
``models`` subpackage and are organized for clear validation, serialization,
and event collection.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeAlias

from flext_core._models import (
    FlextModelsBase,
    FlextModelsBuilder,
    FlextModelsCollections,
    FlextModelsConfig,
    FlextModelsContainer,
    FlextModelsContainers,
    FlextModelsContext,
    FlextModelsContextState,
    FlextModelsCqrs,
    FlextModelsDomainEvent,
    FlextModelsEntity,
    FlextModelsErrors,
    FlextModelsExceptionParams,
    FlextModelsHandler,
    FlextModelsNamespace,
    FlextModelsOptions,
    FlextModelsProjectMetadata,
    FlextModelsPydantic,
    FlextModelsRegistry,
    FlextModelsService,
    FlextModelsServiceState,
    FlextModelsSettings,
)


class FlextModels(
    FlextModelsBase,
    FlextModelsBuilder,
    FlextModelsConfig,
    FlextModelsContainer,
    FlextModelsContainers,
    FlextModelsContext,
    FlextModelsCqrs,
    FlextModelsDomainEvent,
    FlextModelsEntity,
    FlextModelsErrors,
    FlextModelsExceptionParams,
    FlextModelsContextState,
    FlextModelsServiceState,
    FlextModelsHandler,
    FlextModelsCollections,
    FlextModelsNamespace,
    FlextModelsOptions,
    FlextModelsProjectMetadata,
    FlextModelsPydantic,
    FlextModelsRegistry,
    FlextModelsService,
    FlextModelsSettings,
):
    """Facade that groups DDD building blocks for CQRS-ready domains.

    Architecture: Domain layer helper
    Provides strongly typed base classes for entities, aggregates, commands,
    queries, and domain events so dispatcher handlers can enforce invariants,
    collect domain events, and validate inputs through Pydantic v2.

    Core concepts
    - Entity: Domain value object with identity and lifecycle controls.
    - Value: Immutable value objects for pure operations.
    - AggregateRoot: Consistency boundary that aggregates events.
    - Command/Query: Message shapes consumed by dispatcher handlers.
    - DomainEvent: Stored and published through dispatcher pipelines.

    Pydantic v2 integration supplies BaseModel validation, computed fields,
    and JSON-ready serialization for all exported types.
    """

    if TYPE_CHECKING:
        Base: TypeAlias = FlextModelsBuilder.Base
        Identity: TypeAlias = FlextModelsBuilder.Identity
        ParseOptions: TypeAlias = FlextModelsConfig.ParseOptions
        RootModel: TypeAlias = FlextModelsPydantic.RootModel


m = FlextModels
__all__: list[str] = ["FlextModels", "m"]
