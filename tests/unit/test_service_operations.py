"""Behavioral tests for typed service operations (ADR-019, ``u.service_operations``).

Asserts the public contract only: which methods ``u.service_operations``
reports as operations, the frozen ``m.ServiceOperation`` values it returns, and
the ``TypeError`` it raises for every malformed shape. Discovery is lazy, so a
malformed service class is created without error and fails only when asked.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import ClassVar, Self, override

from tests import c, h, m, p, r, s, t, tm, u


class TestsFlextCoreServiceOperations:
    """Public-contract tests for lazy operation discovery."""

    class OperationService(s[bool]):
        """Instance-owned readiness and response formatting for real operations."""

        ready: bool = True
        response_prefix: str = ""

    class CommandService(OperationService):
        """Service with one request operation and one input-less operation."""

        counter: t.Port[p.Tests.Counter] = m.Field(
            exclude=True,
            description="Counter port, never an operation.",
        )

        @override
        def execute(self) -> p.Result[bool]:
            """Execute is part of the kernel, never an operation.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(value=True)

        @h.handler(command=m.Tests.DispatchRequest)
        def dispatch(self, request: p.Tests.DispatchRequest) -> p.Result[str]:
            """Dispatch one command by name.

            The summary is the first docstring line only.

            Returns:
                The resulting ``p.Result[str]``.

            """
            return r[str].ok(self.response_prefix + request.command_name)

        def status(self) -> p.Result[bool]:
            """Report readiness.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(self.ready)

        @property
        def label(self) -> str:
            """A property, which is not an operation."""
            return self.__class__.__name__

        @classmethod
        def build(cls) -> p.Result[bool]:
            """Provide a classmethod, which is not an operation.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(value=True)

        @staticmethod
        def helper() -> p.Result[bool]:
            """Provide a staticmethod, which is not an operation.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(value=True)

        @m.model_validator(mode="after")
        def check_state(self) -> Self:
            """Provide a Pydantic validator, which is not an operation.

            Returns:
                The resulting ``Self``.

            """
            return self

        @staticmethod
        def _private() -> p.Result[bool]:
            """Provide a private method, which is not an operation.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(value=True)

    class ReadSide(OperationService):
        """Sibling declaring ``run``."""

        def run(self) -> p.Result[bool]:
            """Run the read side.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(self.ready)

    class WriteSide(OperationService):
        """Sibling also declaring ``run``."""

        def run(self) -> p.Result[bool]:
            """Run the write side.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(not self.ready)

    class CollidingService(ReadSide, WriteSide):
        """Composes two siblings that both declare ``run``."""

    class AliasedLeftSide(OperationService):
        """Declare a query under its own name and a shared public alias."""

        @h.query()
        def left_query(self) -> p.Result[bool]:
            """Report left-side readiness.

            Returns:
                The resulting readiness.

            """
            return r[bool].ok(self.ready)

        shared_query: ClassVar[Callable[[Self], p.Result[bool]]] = left_query

    class AliasedRightSide(OperationService):
        """Declare a different query under the same public alias."""

        @h.query()
        def right_query(self) -> p.Result[bool]:
            """Report right-side readiness.

            Returns:
                The resulting readiness.

            """
            return r[bool].ok(not self.ready)

        shared_query: ClassVar[Callable[[Self], p.Result[bool]]] = right_query

    class AliasedCollidingService(AliasedLeftSide, AliasedRightSide):
        """Compose siblings whose public aliases collide."""

    class OverridingService(ReadSide):
        """Overrides its parent's operation: not a collision."""

        @override
        def run(self) -> p.Result[bool]:
            """Run the overriding side.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(value=False)

    class EmptyService(s[bool]):
        """Service without operations."""

    class AsyncService(OperationService):
        """Operation declared async."""

        async def fetch(self) -> p.Result[bool]:
            """Fetch asynchronously.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(self.ready)

    class GenericService(OperationService):
        """Operation declaring type parameters."""

        def echo[V: p.Base](self, request: V) -> p.Result[V]:
            """Echo the request generically.

            Returns:
                The resulting ``p.Result[V]``.

            """
            if not self.ready:
                return r[V].fail("Service is not ready")
            return r[V].ok(request)

    class TwoRequestService(OperationService):
        """Operation taking two requests."""

        def join(
            self,
            left: p.Tests.DispatchRequest,
            right: p.Tests.DispatchRequest,
        ) -> p.Result[bool]:
            """Join two requests.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(self.ready and left == right)

    class KeywordOnlyService(OperationService):
        """Operation with a keyword-only request."""

        def send(self, *, request: p.Tests.DispatchRequest) -> p.Result[bool]:
            """Send a request.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(self.ready and bool(request))

    class DefaultRequestService(OperationService):
        """Operation whose request has a default."""

        def send(
            self,
            request: p.Tests.DispatchRequest | None = None,
        ) -> p.Result[bool]:
            """Send an optional request.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(self.ready and request is None)

    class UndocumentedService(OperationService):
        """Operation without a docstring."""

        def _status(self) -> p.Result[bool]:
            return r[bool].ok(self.ready)

        # The public operation is bound to a non-public function, which needs
        # no docstring: discovery reaches ``status`` with ``__doc__`` unset.
        status: ClassVar[Callable[[Self], p.Result[bool]]] = _status

    class PlainReturnService(OperationService):
        """Operation returning a plain value."""

        def status(self) -> bool:
            """Report readiness.

            Returns:
                The resulting ``bool``.

            """
            return self.ready

    class UnionRequestService(OperationService):
        """Operation whose union request is not a protocol."""

        def send(self, request: p.Tests.DispatchRequest | str) -> p.Result[bool]:
            """Send a request.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(self.ready and bool(request))

    class ScalarRequestService(OperationService):
        """Operation whose request is not a Pydantic model."""

        def lookup(self, request: str) -> p.Result[str]:
            """Look up a name.

            Returns:
                The resulting ``p.Result[str]``.

            """
            return r[str].ok(self.response_prefix + request)

    class MissingMetadataService(OperationService):
        """A Protocol request without its explicit schema association."""

        def send(self, request: p.Tests.DispatchRequest) -> p.Result[str]:
            """Send the requested command.

            Returns:
                The requested command name in a successful result.

            """
            return r[str].ok(self.response_prefix + request.command_name)

    class AliasedRequestService(OperationService):
        """A quoted Protocol annotation resolves without eval."""

        @h.handler(command=m.Tests.DispatchRequest)
        def send(self, request: p.Tests.DispatchRequest) -> p.Result[str]:
            """Send the requested command.

            Returns:
                The requested command name in a successful result.

            """
            return r[str].ok(self.response_prefix + request.command_name)

    class MetadataScalarRequestService(OperationService):
        """A scalar annotation cannot replace the public Protocol contract."""

        @h.handler(command=m.Tests.DispatchRequest)
        def send(self, request: str) -> p.Result[str]:
            """Send the requested command.

            Returns:
                The requested command name in a successful result.

            """
            return r[str].ok(self.response_prefix + request)

    class MismatchedMetadataService(OperationService):
        """The explicit schema must provide every consumed Protocol member."""

        @h.handler(command=m.Value)
        def send(self, request: p.Tests.DispatchRequest) -> p.Result[str]:
            """Send the requested command.

            Returns:
                The requested command name in a successful result.

            """
            # mismatched metadata path
            return r[str].ok(self.response_prefix + request.command_name)

    class NonModelMetadataService(OperationService):
        """A metadata command class is not necessarily a request model."""

        @h.handler(command=str)
        def send(self, request: p.Tests.DispatchRequest) -> p.Result[str]:
            """Send the requested command.

            Returns:
                The requested command name in a successful result.

            """
            return r[str].ok(self.response_prefix + request.command_name)

    class InputlessMetadataService(OperationService):
        """An input-less operation cannot consume declared command metadata."""

        @h.handler(command=m.Tests.DispatchRequest)
        def send(self) -> p.Result[str]:
            """Report readiness.

            Returns:
                A successful readiness result.

            """
            return r[str].ok(self.response_prefix + "ready")

    class QueryOnlyService(OperationService):
        """A read-only operation declared with ``@h.query`` and no request."""

        @h.query(options=m.DecoratorConfig(default=True, scope="read"))
        def health(self) -> p.Result[bool]:
            """Report health.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(self.ready)

    class WriteService(OperationService):
        """A command operation carrying the full metadata contract."""

        @h.handler(
            command=m.Tests.DispatchRequest,
            options=m.DecoratorConfig(
                default=True,
                scope="write",
                execution_mode="job",
                requires_ticket=True,
            ),
        )
        def apply(self, request: p.Tests.DispatchRequest) -> p.Result[str]:
            """Apply one command by name.

            Returns:
                The resulting ``p.Result[str]``.

            """
            return r[str].ok(self.response_prefix + request.command_name)

    class QueryRequestService(OperationService):
        """A read operation that still consumes a request model."""

        @h.query(command=m.Tests.DispatchRequest)
        def lookup(self, request: p.Tests.DispatchRequest) -> p.Result[str]:
            """Look up one command by name.

            Returns:
                The resulting ``p.Result[str]``.

            """
            return r[str].ok(self.response_prefix + request.command_name)

    class PublicNameService(OperationService):
        """An operation whose public transport name is hyphenated."""

        @h.query()
        def job_listar(self) -> p.Result[bool]:
            """List jobs.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(self.ready)

    # --- Discovery -------------------------------------------------------

    def test_discovers_request_and_input_less_operations(self) -> None:
        """Only the two public operations are reported, sorted by name."""
        operations = u.service_operations(self.CommandService)

        tm.that(
            [(op.name, op.summary, op.request) for op in operations],
            eq=[
                ("dispatch", "Dispatch one command by name.", m.Tests.DispatchRequest),
                ("status", "Report readiness.", None),
            ],
        )
        tm.ok(operations[0].handler is self.CommandService.dispatch)

    @staticmethod
    @c.Tests.MARK.parametrize(
        ("service_type", "defect"),
        [
            (MissingMetadataService, re.escape(c.ERR_SERVICE_OPERATION_METADATA)),
            (MetadataScalarRequestService, "Protocol"),
            (MismatchedMetadataService, "command_name"),
            (
                NonModelMetadataService,
                re.escape(c.ERR_SERVICE_OPERATION_COMMAND_MODEL),
            ),
            (
                InputlessMetadataService,
                re.escape(c.ERR_SERVICE_OPERATION_INPUTLESS_COMMAND),
            ),
        ],
    )
    def test_request_metadata_has_one_explicit_contract(
        service_type: type[p.Service[bool]],
        defect: str,
    ) -> None:
        """Invalid schema associations fail lazily without annotation inference."""
        with u.Tests.raises(TypeError, match=defect):
            u.service_operations(service_type)

    def test_operations_are_frozen_models(self) -> None:
        """A reported ``m.ServiceOperation`` rejects assignment: it is frozen."""
        operation = u.service_operations(self.CommandService)[0]
        field_name = next(iter(m.ServiceOperation.model_fields))

        with u.Tests.raises(m.ValidationError):
            setattr(operation, field_name, operation.summary)

    def test_quoted_protocol_alias_uses_explicit_model_metadata(self) -> None:
        """A quoted Protocol annotation never becomes a model lookup route."""
        (operation,) = u.service_operations(self.AliasedRequestService)
        tm.ok(operation.request is m.Tests.DispatchRequest)
        tm.ok(operation.handler is self.AliasedRequestService.send)

    def test_discovery_is_cached_per_class(self) -> None:
        """A second call returns the same operations for the same class."""
        first = u.service_operations(self.CommandService)

        tm.ok(u.service_operations(self.CommandService) is first)

    def test_override_of_a_parent_operation_is_not_a_collision(self) -> None:
        """A subclass overriding its parent's operation keeps one operation."""
        operations = u.service_operations(self.OverridingService)

        tm.that(
            [(op.name, op.summary) for op in operations],
            eq=[("run", "Run the overriding side.")],
        )

    def test_malformed_service_class_is_created_without_error(self) -> None:
        """Discovery is lazy: class creation never checks operation shape."""
        service = self.UndocumentedService()
        tm.ok(self.UndocumentedService.status(service).unwrap())

    def test_query_metadata_is_projected(self) -> None:
        """``@h.query`` without a request reports a read operation."""
        (operation,) = u.service_operations(self.QueryOnlyService)

        tm.that(operation.kind, eq=c.HandlerType.QUERY)
        tm.that(operation.default, eq=True)
        tm.that(operation.scope, eq="read")
        tm.that(operation.execution_mode, eq="inline")
        tm.that(operation.requires_ticket, eq=False)
        tm.ok(operation.request is None)
        tm.that(operation.output, eq=bool)

    def test_command_metadata_is_projected(self) -> None:
        """``@h.handler`` carries kind, scope, execution mode and ticket policy."""
        (operation,) = u.service_operations(self.WriteService)

        tm.that(operation.kind, eq=c.HandlerType.COMMAND)
        tm.that(operation.default, eq=True)
        tm.that(operation.scope, eq="write")
        tm.that(operation.execution_mode, eq="job")
        tm.that(operation.requires_ticket, eq=True)
        tm.ok(operation.request is m.Tests.DispatchRequest)
        tm.that(operation.output, eq=str)

    def test_query_with_request_is_projected(self) -> None:
        """``@h.query`` keeps the request model while reporting a read kind."""
        (operation,) = u.service_operations(self.QueryRequestService)

        tm.that(operation.kind, eq=c.HandlerType.QUERY)
        tm.ok(operation.request is m.Tests.DispatchRequest)

    def test_public_name_is_hyphenated(self) -> None:
        """The transport-facing name uses the CLI spelling."""
        (operation,) = u.service_operations(self.PublicNameService)

        tm.that(operation.public_name, eq="job-listar")

    def test_decorated_operations_keep_working(self) -> None:
        """The decorators return the original callable, so behavior is unchanged."""
        service = self.WriteService()
        command = m.Tests.DispatchRequest(
            command_name="x", tenant="tenant-a", environment="prod"
        )

        tm.that(
            self.WriteService.apply(service, command).unwrap(),
            eq="x",
        )
        query_service = self.QueryOnlyService()
        tm.that(self.QueryOnlyService.health(query_service).unwrap(), eq=True)

    # --- Failures --------------------------------------------------------

    @staticmethod
    @c.Tests.MARK.parametrize(
        ("service_type", c.ContextScope.OPERATION, "defect"),
        [
            (AsyncService, "fetch", c.ERR_SERVICE_OPERATION_ASYNC),
            (GenericService, "echo", c.ERR_SERVICE_OPERATION_GENERIC),
            (TwoRequestService, "join", c.ERR_SERVICE_OPERATION_SIGNATURE),
            (KeywordOnlyService, "send", c.ERR_SERVICE_OPERATION_SIGNATURE),
            (DefaultRequestService, "send", c.ERR_SERVICE_OPERATION_SIGNATURE),
            (UndocumentedService, "status", c.ERR_SERVICE_OPERATION_DOCSTRING),
            (PlainReturnService, "status", c.ERR_SERVICE_OPERATION_RESULT),
            (UnionRequestService, "send", c.ERR_SERVICE_OPERATION_REQUEST),
            (ScalarRequestService, "lookup", c.ERR_SERVICE_OPERATION_REQUEST),
        ],
    )
    def test_malformed_operation_raises_with_operation_module_and_fix(
        service_type: type[s[bool]],
        operation: str,
        defect: str,
    ) -> None:
        """Each malformed shape names the operation, module and fix."""
        with u.Tests.raises(TypeError) as raised:
            u.service_operations(service_type)

        message = str(raised.value)
        tm.that(message, has=f"{service_type.__qualname__}.{operation} ")
        tm.that(message, has=f"(module {__name__}, annotation ")
        tm.ok(message.endswith(defect), msg=message)

    def test_sibling_name_collision_raises(self) -> None:
        """Two sibling classes declaring one operation name fail discovery."""
        with u.Tests.raises(TypeError) as raised:
            u.service_operations(self.CollidingService)

        owners = f"{self.ReadSide.__qualname__}, {self.WriteSide.__qualname__}"
        tm.that(
            str(raised.value).endswith(
                c.ERR_SERVICE_OPERATION_COLLISION.format(owners=owners),
            ),
            eq=True,
        )

    def test_aliased_sibling_name_collision_raises(self) -> None:
        """Sibling aliases collide by their public binding, not function names."""
        with u.Tests.raises(TypeError) as raised:
            u.service_operations(self.AliasedCollidingService)

        message = str(raised.value)
        tm.that(
            message,
            has=f"{self.AliasedCollidingService.__qualname__}.shared_query ",
        )
        owners = (
            f"{self.AliasedLeftSide.__qualname__}, "
            f"{self.AliasedRightSide.__qualname__}"
        )
        tm.that(
            message.endswith(c.ERR_SERVICE_OPERATION_COLLISION.format(owners=owners)),
            eq=True,
        )

    class PlainWorker:
        """A class with a public method but no service ancestry."""

        def run(self) -> None:
            """Do nothing; this class is not a service."""

    def test_non_service_class_raises_typed_error(self) -> None:
        """A class outside the service hierarchy fails with a typed TypeError."""
        with u.Tests.raises(TypeError) as raised:
            u.service_operations(self.PlainWorker)

        tm.that(
            str(raised.value),
            eq=c.ERR_SERVICE_NOT_A_SERVICE.format(
                service=self.PlainWorker.__qualname__,
                module=__name__,
                members="execute",
            ),
        )

    def test_service_without_operations_raises(self) -> None:
        """A service whose only public method is the kernel's has no operation."""
        with u.Tests.raises(TypeError) as raised:
            u.service_operations(self.EmptyService)

        tm.that(
            str(raised.value),
            eq=c.ERR_SERVICE_NO_OPERATIONS.format(
                service=self.EmptyService.__qualname__,
                module=__name__,
            ),
        )
