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
from typing import TYPE_CHECKING, ClassVar, Self, override

import flext_infra

from tests import c, h, lazy, m, p, r, s, t, tm, u

if TYPE_CHECKING:
    from pathlib import Path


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
        @h.query()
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

        @h.query()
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

        @h.query()
        def run(self) -> p.Result[bool]:
            """Run the read side.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(self.ready)

    class WriteSide(OperationService):
        """Sibling also declaring ``run``."""

        @h.query()
        def run(self) -> p.Result[bool]:
            """Run the write side.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(not self.ready)

    class CollidingService(ReadSide, WriteSide):
        """Composes two siblings that both declare ``run``."""

    class AliasedLeftSide(OperationService):
        """Declare a query under its own name and an alias of it."""

        @h.query()
        def left_query(self) -> p.Result[bool]:
            """Report left-side readiness.

            Returns:
                The resulting readiness.

            """
            return r[bool].ok(self.ready)

        shared_query: ClassVar[Callable[[Self], p.Result[bool]]] = left_query

    class AliasedRightSide(OperationService):
        """Declare a different query under the same alias name."""

        @h.query()
        def right_query(self) -> p.Result[bool]:
            """Report right-side readiness.

            Returns:
                The resulting readiness.

            """
            return r[bool].ok(not self.ready)

        shared_query: ClassVar[Callable[[Self], p.Result[bool]]] = right_query

    class AliasedCollidingService(AliasedLeftSide, AliasedRightSide):
        """Compose siblings whose aliases share one name."""

    class OverridingService(ReadSide):
        """Overrides its parent's operation: not a collision."""

        @override
        @h.query()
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

        @h.query()
        async def fetch(self) -> p.Result[bool]:
            """Fetch asynchronously.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(self.ready)

    class GenericService(OperationService):
        """Operation declaring type parameters."""

        @h.query()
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

        @h.query()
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

        @h.query()
        def send(self, *, request: p.Tests.DispatchRequest) -> p.Result[bool]:
            """Send a request.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(self.ready and bool(request))

    class DefaultRequestService(OperationService):
        """Operation whose request has a default."""

        @h.query()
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

        @h.query()
        def status(self) -> p.Result[bool]:
            """Report readiness; the summary is unset below.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(self.ready)

        # The declared operation reaches discovery with ``__doc__`` unset.
        status.__doc__ = None

    class PlainReturnService(OperationService):
        """Operation returning a plain value."""

        @h.query()
        def status(self) -> bool:
            """Report readiness.

            Returns:
                The resulting ``bool``.

            """
            return self.ready

    class UnionRequestService(OperationService):
        """Operation whose union request is not a protocol."""

        @h.query()
        def send(self, request: p.Tests.DispatchRequest | str) -> p.Result[bool]:
            """Send a request.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(self.ready and bool(request))

    class ScalarRequestService(OperationService):
        """Operation whose request is not a Pydantic model."""

        @h.query()
        def lookup(self, request: str) -> p.Result[str]:
            """Look up a name.

            Returns:
                The resulting ``p.Result[str]``.

            """
            return r[str].ok(self.response_prefix + request)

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
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("service_type", "defect"),
        [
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
        with flext_infra.FlextInfraTestRunner.nodes.raises(TypeError, match=defect):
            u.service_operations(service_type)

    def test_operations_are_frozen_models(self) -> None:
        """A reported ``m.ServiceOperation`` rejects assignment: it is frozen."""
        operation = u.service_operations(self.CommandService)[0]
        field_name = next(iter(m.ServiceOperation.model_fields))

        with flext_infra.FlextInfraTestRunner.nodes.raises(m.ValidationError):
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
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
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
        with flext_infra.FlextInfraTestRunner.nodes.raises(TypeError) as raised:
            u.service_operations(service_type)

        message = str(raised.value)
        tm.that(message, has=f"{service_type.__qualname__}.{operation} ")
        tm.that(message, has=f"(module {__name__}, annotation ")
        tm.ok(message.endswith(defect), msg=message)

    def test_sibling_name_collision_raises(self) -> None:
        """Two sibling classes declaring one operation name fail discovery."""
        with flext_infra.FlextInfraTestRunner.nodes.raises(TypeError) as raised:
            u.service_operations(self.CollidingService)

        owners = f"{self.ReadSide.__qualname__}, {self.WriteSide.__qualname__}"
        tm.that(
            str(raised.value).endswith(
                c.ERR_SERVICE_OPERATION_COLLISION.format(owners=owners),
            ),
            eq=True,
        )

    def test_alias_of_another_method_is_not_an_operation(self) -> None:
        """An alias bound to another method's function names no operation.

        Identity is the defining module and name (ADR-028 Decision 20 item 7),
        so sibling aliases sharing one public name never collide.
        """
        operations = u.service_operations(self.AliasedCollidingService)

        tm.that([o.name for o in operations], eq=["left_query", "right_query"])

    class PlainWorker:
        """A class with a public method but no service ancestry."""

        @h.query()
        def run(self) -> None:
            """Do nothing; this class is not a service."""

    def test_non_service_class_raises_typed_error(self) -> None:
        """A class outside the service hierarchy fails with a typed TypeError."""
        with flext_infra.FlextInfraTestRunner.nodes.raises(TypeError) as raised:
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
        with flext_infra.FlextInfraTestRunner.nodes.raises(TypeError) as raised:
            u.service_operations(self.EmptyService)

        tm.that(
            str(raised.value),
            eq=c.ERR_SERVICE_NO_OPERATIONS.format(
                service=self.EmptyService.__qualname__,
                module=__name__,
            ),
        )

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("module", "service", "names"),
        [
            ("service", "ListingService", ["fetch_items", "inherited", "status"]),
            ("facade_service", "FacadeService", ["ping"]),
            ("facade_child", "FacadeChild", ["ping", "pong"]),
            (
                "decorated_service",
                "DecoratedService",
                ["plain", "read_job", "run_job"],
            ),
            ("root_service", "RootService", ["root_op"]),
            ("root_child", "RootChild", ["child_op", "root_op"]),
            ("generic_service", "GenericService", ["generic_op"]),
            ("nested_index_service", "NestedIndexService", ["nested_op"]),
            ("shadow_child", "ShadowChild", ["kept"]),
            ("alias_service", "AliasService", ["plain"]),
            ("cell_generic_service", "CellGenericService", ["cell_op"]),
            ("cache_service", "CacheService", ["plain"]),
            ("override_service", "OverrideService", ["root_op"]),
            ("comprehension_service", "ComprehensionService", ["run"]),
            ("classvar_service", "ClassVarAliasService", ["run"]),
            ("classvar_service", "FieldDefaultService", ["plain"]),
            ("imported_alias_service", "ImportedAliasService", ["plain"]),
            ("classmethod_child", "ClassmethodChild", ["child_op"]),
            ("alias_op_service", "AliasOpService", ["run_report"]),
            ("alias_base_service", "AliasBaseService", ["based"]),
            ("self_named_service", "RootService", ["own_op", "root_op"]),
        ],
    )
    def test_module_declared_service_operations(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
        module: str,
        service: str,
        names: list[str],
    ) -> None:
        """Module-declared services expose only their declared operations."""
        package = f"service_operations_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        with tm.scope(python_paths=[str(tmp_path)]):
            operations = u.service_operations(
                getattr(lazy.load(f"{package}.{module}"), service),
            )
            tm.that([o.name for o in operations], eq=names)

    @staticmethod
    def test_module_declared_operation_public_name_and_summary(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """Operations carry their transport name and first docstring line."""
        package = f"service_operations_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        with tm.scope(python_paths=[str(tmp_path)]):
            operations = u.service_operations(
                lazy.load(f"{package}.service").ListingService,
            )
            tm.that(operations[0].public_name, eq="fetch-items")
            tm.that(operations[2].summary, eq="Report readiness.")

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("module", "service", "defect"),
        [
            ("undocumented_service", "UndocumentedService", "docstring"),
            ("async_service", "AsyncService", "async"),
            ("generic_op_service", "GenericOpService", "generic"),
            ("empty_service", "EmptyService", "empty"),
        ],
    )
    def test_module_declared_operation_rule_raises(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
        module: str,
        service: str,
        defect: str,
    ) -> None:
        """A module-declared defect raises the operation rule's own message."""
        package = f"service_operations_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        module_path = f"{package}.{module}"
        message = {
            "docstring": c.ERR_SERVICE_OPERATION_DOCSTRING,
            "async": c.ERR_SERVICE_OPERATION_ASYNC,
            "generic": c.ERR_SERVICE_OPERATION_GENERIC,
            "empty": c.ERR_SERVICE_NO_OPERATIONS.format(
                service=service,
                module=module_path,
            ),
        }[defect]
        with (
            tm.scope(python_paths=[str(tmp_path)]),
            flext_infra.FlextInfraTestRunner.nodes.raises(
                TypeError, match=re.escape(message)
            ),
        ):
            u.service_operations(getattr(lazy.load(module_path), service))
