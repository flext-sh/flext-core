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
from types import CodeType, FunctionType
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

from flext_core import c, lazy, m, p, t
from flext_core._utilities import FlextUtilitiesModelRuntime

if TYPE_CHECKING:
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
        config_raw = vars(func).get(c.FACTORY_ATTR)
        if not isinstance(config_raw, m.FactoryDecoratorConfig):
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
        the operation, annotation, module and fix. Results are cached per class.

        Returns:
            The typed operations of a service class, sorted by name.

        Raises:
            TypeError: If the class is not a service or declares no operation.

        """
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
        names = {
            name
            for operation_owner in selected
            for name in vars(operation_owner)
            if not name.startswith("_")
        } - set(dir(service_facade))
        operations = tuple(
            FlextUtilitiesDiscovery._operation(
                service_type, below, name, member, metadata
            )
            for name in sorted(names)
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
                metadata := FlextUtilitiesModelRuntime.handler_metadata(
                    member,
                    name=f"{member.__module__}.{service_type.__qualname__}.{name}",
                )
            )
            is not None
        )
        if not operations:
            msg = c.ERR_SERVICE_NO_OPERATIONS.format(
                service=service_type.__qualname__,
                module=service_type.__module__,
            )
            raise TypeError(msg)
        return operations

    @staticmethod
    def service_operation_listing(
        module_path: str,
        qualname: str,
    ) -> tuple[p.ServiceOperationListing, ...]:
        """List the operations of a service class without importing its module.

        The class linearization and each class body are decoded from bytecode;
        classes from the service root down are merged in MRO order, first
        definition winning, and the result is sorted by name.

        Returns:
            The name and summary of each public operation.

        Raises:
            TypeError: If a class statement or base below the service root is
                not decodable (chained from the decoding failure), or the
                class is not a service.

        """
        root = FlextUtilitiesDiscovery._service_root(
            lazy.load("flext_core.service").FlextService,
        )
        stop = (root.__module__, root.__qualname__)
        try:
            order = lazy.class_resolution_order(
                ((module_path, qualname),), stop=stop, strict=True
            )
            below = order[: order.index(stop)] if stop in order else None
            owners = [
                (
                    owner[0],
                    dict(
                        lazy.class_operations(
                            *owner,
                            declaring=c.OPERATION_DECORATORS,
                            transparent=c.TRANSPARENT_DECORATORS,
                            excluded=c.NON_OPERATION_DECORATORS,
                        ),
                    ),
                    lazy.class_members(*owner),
                )
                for owner in below or ()
            ]
        except (
            AttributeError,
            ImportError,
            LookupError,
            OSError,
            StopIteration,
            SyntaxError,
            TypeError,
        ) as error:
            msg = c.ERR_SERVICE_LISTING_UNDECODABLE.format(
                service=qualname,
                module=module_path,
                reason=error,
            )
            raise TypeError(msg) from error
        if below is None:
            msg = c.ERR_SERVICE_NOT_A_SERVICE.format(
                service=qualname,
                module=module_path,
                members=", ".join(sorted(FlextUtilitiesDiscovery._service_members())),
            )
            raise TypeError(msg)
        hidden = frozenset(dir(root))
        merged: dict[str, tuple[str, CodeType]] = {}
        bound = set[str]()
        for owner_module, operations, members in owners:
            # The most derived class binding a name decides it: a property or
            # classmethod there hides the base operation of the same name.
            for name in members:
                if name not in bound and name in operations and name not in hidden:
                    merged[name] = (owner_module, operations[name])
                bound.add(name)
        if not merged:
            msg = c.ERR_SERVICE_NO_OPERATIONS.format(
                service=qualname,
                module=module_path,
            )
            raise TypeError(msg)
        return tuple(
            m.ServiceOperationListing(
                name=name,
                public_name=name.replace("_", "-"),
                summary=FlextUtilitiesDiscovery._listed_summary(
                    qualname,
                    name,
                    *merged[name],
                ),
            )
            for name in sorted(merged)
        )

    @staticmethod
    def _listed_summary(
        qualname: str,
        name: str,
        module: str,
        code: CodeType,
    ) -> str:
        """Apply the bytecode-decidable rules of ``_operation`` to one listing.

        The async, generic and docstring checks of the execution level run in
        its order on the decoded function, raising its defect.

        Returns:
            The first docstring line.

        Raises:
            TypeError: When the operation breaks one of those rules.

        """
        generic = code.co_name.startswith(lazy.generic_scope_prefix)
        declared = code.co_name.removeprefix(lazy.generic_scope_prefix).rstrip(">")
        func = next(
            (
                const
                for const in code.co_consts
                if isinstance(const, CodeType) and const.co_name == declared
            ),
            code,
        )
        arguments = func.co_varnames[: func.co_argcount + func.co_kwonlyargcount]
        doc = func.co_consts[0] if func.co_consts else None
        if func.co_flags & (inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR):
            defect = c.ERR_SERVICE_OPERATION_ASYNC
        elif generic:
            defect = c.ERR_SERVICE_OPERATION_GENERIC
        elif not isinstance(doc, str) or not doc.strip():
            defect = c.ERR_SERVICE_OPERATION_DOCSTRING
        else:
            return doc.strip().splitlines()[0]
        raise TypeError(
            c.ERR_SERVICE_OPERATION.format(
                service=qualname,
                operation=name,
                module=module,
                annotation=f"({', '.join(arguments)})",
                defect=defect,
            ),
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
            msg = c.ERR_SERVICE_NOT_A_SERVICE.format(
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
        return m.ServiceOperation(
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
        owners = [owner for owner in below if func.__name__ in vars(owner)]
        if any(not issubclass(owners[0], owner) for owner in owners[1:]):
            siblings = ", ".join(owner.__qualname__ for owner in owners)
            defect = c.ERR_SERVICE_OPERATION_COLLISION.format(owners=siblings)
            raise error(where, signature, defect)
        if inspect.iscoroutinefunction(func) or inspect.isasyncgenfunction(func):
            raise error(where, signature, c.ERR_SERVICE_OPERATION_ASYNC)
        if func.__type_params__:
            raise error(where, signature, c.ERR_SERVICE_OPERATION_GENERIC)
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
            raise error(where, signature, c.ERR_SERVICE_OPERATION_SIGNATURE)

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
                c.ERR_SERVICE_OPERATION_DOCSTRING,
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
            raise error(where, signature, c.ERR_SERVICE_OPERATION_RESULT)
        returned = hints["return"]
        if get_origin(returned) is not p.Result:
            raise error(where, annotations["return"], c.ERR_SERVICE_OPERATION_RESULT)
        params = tuple(signature.parameters.values())[1:]
        if not params:
            if metadata.command is not None:
                raise error(
                    where,
                    signature,
                    c.ERR_SERVICE_OPERATION_INPUTLESS_COMMAND,
                )
            return None
        param = params[0]
        annotation = annotations.get(param.name, signature)
        contract = hints.get(param.name)
        while isinstance(contract, TypeAliasType):
            contract = contract.__value__
        if not isinstance(contract, type) or not is_protocol(contract):
            raise error(where, annotation, c.ERR_SERVICE_OPERATION_REQUEST)
        request = metadata.command
        if request is None or not issubclass(request, BaseModel):
            raise error(where, annotation, c.ERR_SERVICE_OPERATION_COMMAND_MODEL)
        missing = get_protocol_members(contract) - (
            request.model_fields.keys() | set(dir(request))
        )
        if missing:
            defect = c.ERR_SERVICE_OPERATION_PROTOCOL.format(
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
            c.ERR_SERVICE_OPERATION.format(
                service=service_type.__qualname__,
                operation=operation,
                module=module,
                annotation=annotation,
                defect=defect,
            ),
        )


__all__: list[str] = ["FlextUtilitiesDiscovery"]
