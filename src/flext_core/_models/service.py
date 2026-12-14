"""Domain service runtime models extracted from FlextModels.

This module contains the FlextModelsService class with the service runtime and
bootstrap option models as nested classes. It should NOT be imported directly -
use FlextModels.Service instead.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import MutableSequence
from typing import ClassVar

from flext_core import c, p, t
from flext_core._models import FlextModelsBase, FlextModelsPydantic


class FlextModelsService:
    """Domain service pattern container class.

    This class acts as a namespace container for domain service patterns.
    All nested classes are accessed via FlextModels.Service.* in the main models.py.
    """

    class ServiceRuntime(FlextModelsBase.ArbitraryTypesModel):
        """Shared runtime state for services and infrastructure collaborators.

        Construction applies each port's runtime instance contract. For
        runtime-checkable Protocols this checks the required members; static
        compatibility and the actual public call establish signature and
        behavioral guarantees separately.
        """

        model_config: ClassVar[FlextModelsPydantic.ConfigDict] = (
            FlextModelsPydantic.ConfigDict(frozen=True)
        )

        settings: t.Port[p.Settings] = FlextModelsPydantic.Field(
            exclude=True,
            description="Service configuration settings for runtime behavior.",
        )
        context: t.Port[p.Context] = FlextModelsPydantic.Field(
            exclude=True,
            description="Execution context carrying correlation and tracing metadata.",
        )
        container: t.Port[p.Container] = FlextModelsPydantic.Field(
            exclude=True,
            description="Dependency injection container scoped to this runtime.",
        )
        dispatcher: t.Port[p.Dispatcher] = FlextModelsPydantic.Field(
            exclude=True,
            description="Dispatcher resolved for CQRS routing in this runtime.",
        )
        logger: t.Port[p.Logger] = FlextModelsPydantic.Field(
            description="Logging destination elected by the composition root.",
        )
        logger_injected: bool = FlextModelsPydantic.Field(
            default=False,
            description="Keep an explicit logger when transport settings are rebound.",
        )

    class RuntimeBootstrapOptions(FlextModelsBase.ArbitraryTypesModel):
        """Options a service base declares to build its runtime.

        Every field is optional: an absent value means the runtime derives it
        from its canonical owner (the settings class, a fresh context, the
        container's command bus).
        """

        model_config: ClassVar[FlextModelsPydantic.ConfigDict] = (
            FlextModelsPydantic.ConfigDict(frozen=True)
        )

        settings: t.Port[p.Settings] | None = FlextModelsPydantic.Field(
            default=None,
            exclude=True,
            description=(
                "Settings source cloned once into the elected container scope."
            ),
        )
        settings_type: t.Port[p.SettingsType] | None = FlextModelsPydantic.Field(
            default=None,
            exclude=True,
            description="FlextSettings class used to load runtime settings.",
        )
        settings_overrides: t.JsonMapping | None = FlextModelsPydantic.Field(
            default=None,
            description=(
                "Key-value overrides applied on top of the loaded configuration."
            ),
        )
        context: t.Port[p.Context] | None = FlextModelsPydantic.Field(
            default=None,
            exclude=True,
            description="Pre-built execution context to inject into the runtime.",
        )
        container: t.Port[p.Container] | None = FlextModelsPydantic.Field(
            default=None,
            exclude=True,
            description=(
                "Existing container whose public DI registrations "
                "the runtime preserves."
            ),
        )
        dispatcher: t.Port[p.Dispatcher] | None = FlextModelsPydantic.Field(
            default=None,
            exclude=True,
            description="Pre-built dispatcher injected into the runtime.",
        )
        logger: t.Port[p.Logger] | None = FlextModelsPydantic.Field(
            default=None,
            description="Logging dependency; absent selects the runtime policy.",
        )
        logging_options: t.Port[p.StructlogOptions] | None = FlextModelsPydantic.Field(
            default=None,
            description="Programmatic logging extensions elected by the root.",
        )

    class ServiceOperation(FlextModelsBase.ContractModel):
        """One typed operation of a service, as ``u.service_operations`` reports it.

        An operation is a public instance method declared below ``FlextService``
        that takes nothing or one request Protocol and returns ``p.Result``.
        ``h.handler`` supplies its concrete request model; the original function
        is retained so execution never looks up a replacement by method name.
        """

        name: str = FlextModelsPydantic.Field(
            description="Method name that implements the operation.",
        )
        public_name: str = FlextModelsPydantic.Field(
            description="Transport-facing name of the operation.",
        )
        summary: str = FlextModelsPydantic.Field(
            description="First docstring line of the operation.",
        )
        kind: c.HandlerType = FlextModelsPydantic.Field(
            description="CQRS kind: query for reads, command for writes.",
        )
        default: bool = FlextModelsPydantic.Field(
            description="Whether this operation is the service default.",
        )
        scope: str = FlextModelsPydantic.Field(
            pattern="^(read|write|admin)$",
            description="Access scope required to invoke the operation.",
        )
        execution_mode: str = FlextModelsPydantic.Field(
            pattern="^(inline|job)$",
            description="Whether the operation runs inline or as a job.",
        )
        requires_ticket: bool = FlextModelsPydantic.Field(
            description="Whether the operation requires a change ticket.",
        )
        request: t.ModelClass[t.BaseModelType] | None = FlextModelsPydantic.Field(
            description="Pydantic request model, or None for an input-less operation.",
        )
        output: type | None = FlextModelsPydantic.Field(
            description="Output type carried by the operation's result, or None.",
        )
        handler: t.Port[p.ServiceOperationHandler] = FlextModelsPydantic.Field(
            exclude=True,
            description=(
                "Original unbound operation, invoked with the provided service."
            ),
        )

    class ServiceOperationListing(FlextModelsBase.ContractModel):
        """Name and summary of one operation declared by the loaded service."""

        name: str = FlextModelsPydantic.Field(
            description="Method name that implements the operation.",
        )
        public_name: str = FlextModelsPydantic.Field(
            description="Transport-facing name of the operation.",
        )
        summary: str = FlextModelsPydantic.Field(
            description="First docstring line of the operation.",
        )


__all__: MutableSequence[str] = ["FlextModelsService"]
