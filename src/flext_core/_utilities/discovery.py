"""Factory and service-operation discovery.

Factory discovery serves container and decorator auto-registration without
circular dependencies. Service-operation discovery (ADR-019) reads the typed
operations of a service class lazily, when a CLI or tool asks for them, and
never at class creation.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import functools
import inspect
import operator
from collections.abc import Sequence
from types import FunctionType
from typing import (
    TYPE_CHECKING,
    TypeAliasType,
    get_args,
    get_origin,
    get_protocol_members,
    get_type_hints,
    is_protocol,
)

from pydantic import BaseModel

import flext_core
from flext_core import _utilities, p, t

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType


class FlextUtilitiesDiscovery:
    """Auto-discovery of @factory() functions and typed service operations."""

    @staticmethod
    def _factory_config_for(
        module: ModuleType,
        name: str,
    ) -> p.FactoryDecoratorConfig | None:
        func = vars(module).get(name)
        if func is None or not callable(func):
            return None
        config_raw = vars(func).get(flext_core.c.FACTORY_ATTR)
        if not isinstance(config_raw, flext_core.m.FactoryDecoratorConfig):
            return None
        return config_raw

    @staticmethod
    def scan_module(
        module: ModuleType,
    ) -> Sequence[tuple[str, p.FactoryDecoratorConfig]]:
        """Scan module for @factory()-decorated functions, sorted by name.

        Returns:
            The resulting ``Sequence[tuple[str,
                p.FactoryDecoratorConfig]]``.

        """
        return sorted(
            [
                (name, config)
                for name in dir(module)
                if not name.startswith("_")
                and (
                    config := FlextUtilitiesDiscovery._factory_config_for(module, name)
                )
                is not None
            ],
            key=operator.itemgetter(0),
        )

    @staticmethod
    @functools.cache
    def service_operations(
        service_type: type[p.Service[p.Base]],
        *,
        owner: type | None = None,
        names: tuple[str, ...] | None = None,
    ) -> tuple[p.ServiceOperation, ...]:
        """Return the typed operations of a service class, sorted by name.

        An operation is a plain public function declared under its own name in
        a class of the MRO below ``FlextService`` and carrying its own
        ``h.handler``/``h.query``
        metadata (ADR-028 Decision 20 item 7); an explicit owner selects an
        inherited operation family from that same MRO. Every other member,
        and every name ``FlextService`` exposes, is not an operation. A
        malformed operation, a sibling-class name
        collision, or a service without operations raises ``TypeError`` naming
        the operation, annotation, module and fix. ``names`` selects, by method
        name, what a transport publishes (ADR-041 Decision 2). Results are cached
        per class.

        Returns:
            The typed operations of a service class, sorted by name.

        Raises:
            TypeError: If the class is not a service, declares no operation, or
                does not declare a selected name.

        """
        if names is not None:
            catalog = FlextUtilitiesDiscovery.service_operations(
                service_type, owner=owner
            )
            declared = {operation.name for operation in catalog}
            if unknown := sorted(set(names) - declared):
                raise TypeError(
                    flext_core.c.ERR_SERVICE_UNKNOWN_OPERATION.format(
                        service=service_type.__qualname__,
                        module=service_type.__module__,
                        unknown=", ".join(unknown),
                        declared=", ".join(sorted(declared)),
                    )
                )
            return tuple(operation for operation in catalog if operation.name in names)
        service_facade = FlextUtilitiesDiscovery._service_root(service_type)
        below = service_type.__mro__[: service_type.__mro__.index(service_facade)]
        if owner is not None and owner not in below:
            message = (
                f"Operation owner {owner.__qualname__} is not inherited by "
                f"{service_type.__qualname__}"
            )
            raise TypeError(message)
        selected = (
            below
            if owner is None
            else tuple(base for base in owner.__mro__ if base in below)
        )
        members = {
            name
            for operation_owner in selected
            for name in vars(operation_owner)
            if not name.startswith("_")
        } - set(dir(service_facade))
        operations = tuple(
            FlextUtilitiesDiscovery._operation(
                service_type, below, name, member, metadata
            )
            for name in sorted(members)
            if isinstance(
                member := inspect.getattr_static(service_type, name),
                FunctionType,
            )
            # Identity is the defining module and name: a function bound under
            # another name or from another class names no operation here.
            and (
                defining := next(
                    base for base in service_type.__mro__ if name in vars(base)
                )
            )
            and member.__module__ == defining.__module__
            and member.__qualname__ == f"{defining.__qualname__}.{name}"
            and (
                metadata := _utilities.FlextUtilitiesModelRuntime.handler_metadata(
                    member,
                    name=f"{member.__module__}.{service_type.__qualname__}.{name}",
                )
            )
            is not None
        )
        if not operations:
            msg = flext_core.c.ERR_SERVICE_NO_OPERATIONS.format(
                service=service_type.__qualname__,
                module=service_type.__module__,
            )
            raise TypeError(msg)
        return operations

    @staticmethod
    def invoke_operation[R: p.Base](
        operation: p.ServiceOperation,
        provide: Callable[[], p.Service[R]],
        payload: p.ModelInput,
    ) -> p.Result[t.JsonPayload]:
        """Parse one transport payload and run its catalogued operation.

        Every transport calls this and nothing else (ADR-019 Decision 5). The
        payload is a mapping, or the request instance a transport already
        built, which passes through unchanged. A transport carries text, so a
        strict request still accepts a date, an enum or a number written as
        text (ADR-041 Decision 1). Rejected input returns before
        ``provide`` builds the service, so it reaches no adapter. An input-less
        operation rejects any field. Exceptions the operation raises escape.

        Args:
            operation: Operation reported by ``service_operations``.
            provide: Builds the owning service once the input is valid.
            payload: Raw mapping or an instance of the operation's request.

        Returns:
            The operation's own result, or the validation failure.

        """
        request = operation.request
        if request is None:
            rejected = flext_core.r.from_validation(
                payload.model_dump()
                if isinstance(payload, p.HasModelDump)
                else payload,
                flext_core.m.ContractModel,
            )
            return rejected if rejected.failure else operation.handler(provide())
        parsed = flext_core.r.from_validation(payload, request, strict=False)
        if parsed.failure:
            return parsed
        return operation.handler(provide(), parsed.value)

    @staticmethod
    @functools.cache
    def service_operation_listing(
        module_path: str,
        qualname: str,
    ) -> tuple[p.ServiceOperationListing, ...]:
        """List the operations of a service class read from the loaded class.

        The module is imported through the lazy loader and the members are read
        from the real class over its ``__mro__``: classes from the service root
        down are merged in MRO order, first definition winning, and the result
        is sorted by name. Nothing is read from bytecode or source.

        Returns:
            The name and summary of each public operation.

        Raises:
            TypeError: If the class is not a service or has no operations.

        """
        root = FlextUtilitiesDiscovery._service_root(
            flext_core.lazy.load("flext_core.service").FlextService,
        )
        loaded: object = flext_core.lazy.load(module_path)
        for segment in qualname.split("."):
            loaded = getattr(loaded, segment)
        if not isinstance(loaded, type) or root not in loaded.__mro__:
            members = FlextUtilitiesDiscovery._service_members()
            msg = flext_core.c.ERR_SERVICE_NOT_A_SERVICE.format(
                service=qualname,
                module=module_path,
                members=", ".join(sorted(members)),
            )
            raise TypeError(msg)
        return tuple(
            flext_core.m.ServiceOperationListing(
                name=operation.name,
                public_name=operation.public_name,
                summary=operation.summary,
            )
            for operation in FlextUtilitiesDiscovery.service_operations(loaded)
        )

    @staticmethod
    def _service_members() -> frozenset[str]:
        """Return the members ``p.Service`` declares beyond its bases.

        Returns:
            The member names.

        """
        return get_protocol_members(p.Service) & vars(p.Service).keys()

    @staticmethod
    def _service_root(service_type: type) -> type:
        """Return the MRO class that first declares the service's own members.

        The members are the ones ``p.Service`` declares beyond its bases
        (``execute``), so the root is derived from the protocol, never from a
        module name. Operations are declared only below it.

        Returns:
            The base-most MRO class declaring every own ``p.Service`` member.

        Raises:
            TypeError: If no MRO class declares them.

        """
        members = FlextUtilitiesDiscovery._service_members()
        roots = [
            klass
            for klass in service_type.__mro__
            if not is_protocol(klass) and members <= vars(klass).keys()
        ]
        if not roots:
            msg = flext_core.c.ERR_SERVICE_NOT_A_SERVICE.format(
                service=service_type.__qualname__,
                module=service_type.__module__,
                members=", ".join(sorted(members)),
            )
            raise TypeError(msg)
        return roots[-1]

    @staticmethod
    def _operation(
        service_type: type,
        below: tuple[type, ...],
        name: str,
        func: FunctionType,
        metadata: p.DecoratorConfig,
    ) -> p.ServiceOperation:
        """Validate one operation's shape and build its typed description.

        Returns:
            The resulting ``m.ServiceOperation``.

        """
        where = (service_type, name, func.__module__)
        signature = inspect.signature(func)
        FlextUtilitiesDiscovery._validate_operation_shape(func, below, where, signature)
        doc = FlextUtilitiesDiscovery._require_operation_docstring(
            func,
            where,
            signature,
        )
        request = FlextUtilitiesDiscovery._resolve_operation_request(
            func,
            metadata,
            where,
            signature,
        )
        return flext_core.m.ServiceOperation(
            name=name,
            public_name=name.replace("_", "-"),
            summary=doc.strip().splitlines()[0],
            kind=metadata.handler_type,
            default=metadata.default,
            scope=metadata.scope,
            execution_mode=metadata.execution_mode,
            requires_ticket=metadata.requires_ticket,
            request=request,
            output=FlextUtilitiesDiscovery._resolve_operation_output(func),
            handler=func,
        )

    @staticmethod
    def _validate_operation_shape(
        func: FunctionType,
        below: tuple[type, ...],
        where: tuple[type, str, str],
        signature: inspect.Signature,
    ) -> None:
        """Raise on shape defects: collisions, async, generics, signatures."""
        error = FlextUtilitiesDiscovery._error
        owners = [owner for owner in below if where[1] in vars(owner)]
        if any(not issubclass(owners[0], owner) for owner in owners[1:]):
            siblings = ", ".join(owner.__qualname__ for owner in owners)
            defect = flext_core.c.ERR_SERVICE_OPERATION_COLLISION.format(
                owners=siblings
            )
            raise error(where, signature, defect)
        if inspect.iscoroutinefunction(func) or inspect.isasyncgenfunction(func):
            raise error(where, signature, flext_core.c.ERR_SERVICE_OPERATION_ASYNC)
        if func.__type_params__:
            raise error(where, signature, flext_core.c.ERR_SERVICE_OPERATION_GENERIC)
        params = tuple(signature.parameters.values())
        requests = params[1:]
        if (
            not params
            or len(requests) > 1
            or any(
                param.kind is not param.POSITIONAL_OR_KEYWORD
                or param.default is not param.empty
                for param in params
            )
        ):
            raise error(where, signature, flext_core.c.ERR_SERVICE_OPERATION_SIGNATURE)

    @staticmethod
    def _require_operation_docstring(
        func: FunctionType,
        where: tuple[type, str, str],
        signature: inspect.Signature,
    ) -> str:
        """Return the operation docstring, raising when missing or blank.

        Returns:
            The resulting ``str``.

        """
        error = FlextUtilitiesDiscovery._error
        doc = func.__doc__
        if doc is None or not doc.strip():
            raise error(
                where,
                signature,
                flext_core.c.ERR_SERVICE_OPERATION_DOCSTRING,
            )
        return doc

    @staticmethod
    def _resolve_operation_request(
        func: FunctionType,
        metadata: p.DecoratorConfig,
        where: tuple[type, str, str],
        signature: inspect.Signature,
    ) -> t.ModelClass[t.BaseModelType] | None:
        """Resolve a request Protocol and its single explicit model declaration.

        Returns:
            The resulting ``type | None``.

        """
        error = FlextUtilitiesDiscovery._error
        annotations = inspect.get_annotations(func)
        hints = get_type_hints(func)
        if "return" not in hints:
            raise error(where, signature, flext_core.c.ERR_SERVICE_OPERATION_RESULT)
        returned = hints["return"]
        if get_origin(returned) is not p.Result:
            raise error(
                where, annotations["return"], flext_core.c.ERR_SERVICE_OPERATION_RESULT
            )
        params = tuple(signature.parameters.values())[1:]
        if not params:
            if metadata.command is not None:
                raise error(
                    where,
                    signature,
                    flext_core.c.ERR_SERVICE_OPERATION_INPUTLESS_COMMAND,
                )
            return None
        param = params[0]
        annotation = annotations.get(param.name, signature)
        contract = hints.get(param.name)
        while isinstance(contract, TypeAliasType):
            contract = contract.__value__
        if not isinstance(contract, type) or not is_protocol(contract):
            raise error(where, annotation, flext_core.c.ERR_SERVICE_OPERATION_REQUEST)
        request = metadata.command
        if request is None or not issubclass(request, BaseModel):
            raise error(
                where, annotation, flext_core.c.ERR_SERVICE_OPERATION_COMMAND_MODEL
            )
        missing = get_protocol_members(contract) - (
            request.model_fields.keys() | set(dir(request))
        )
        if missing:
            defect = flext_core.c.ERR_SERVICE_OPERATION_PROTOCOL.format(
                missing=", ".join(sorted(missing))
            )
            raise error(where, annotation, defect)
        return request

    @staticmethod
    def _resolve_operation_output(
        func: FunctionType,
    ) -> type | None:
        """Return the type carried by the operation's ``p.Result`` annotation.

        Returns:
            The declared output class, or None when the result carries a
            non-class annotation.

        """
        returned = get_type_hints(func).get("return")
        if get_origin(returned) is not p.Result:
            return None
        arguments = get_args(returned)
        output = arguments[0] if arguments else None
        return output if isinstance(output, type) else None

    @staticmethod
    def _error(
        where: tuple[type, str, str],
        annotation: t.TypeHintSpecifier | inspect.Signature,
        defect: str,
    ) -> TypeError:
        """Build the operation's ``TypeError`` naming annotation, module and fix.

        Returns:
            The resulting ``TypeError``.

        """
        service_type, operation, module = where
        return TypeError(
            flext_core.c.ERR_SERVICE_OPERATION.format(
                service=service_type.__qualname__,
                operation=operation,
                module=module,
                annotation=annotation,
                defect=defect,
            ),
        )


__all__: list[str] = ["FlextUtilitiesDiscovery"]
