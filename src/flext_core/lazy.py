"""PEP 562 lazy export helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import builtins
import dis
import inspect
import sys
from types import CodeType
from typing import TYPE_CHECKING

from flext_core.flextlazy_attribute import FlextLazyAttribute
from flext_core.flextlazy_exports import FlextLazyExports
from flext_core.flextlazy_member import FlextLazyMember
from flext_core.flextlazy_namespace import (
    LAZY_STATE,
    FlextLazyNamespaceMeta,
    FlextModelMeta,
)

if TYPE_CHECKING:
    from collections.abc import Sequence, Set as AbstractSet


class FlextLazy(FlextLazyExports):
    """Public lazy export facade."""

    def class_members(self, module_path: str, qualname: str) -> tuple[str, ...]:
        """Return the member names a class body stores, decoded without import.

        Returns:
            The non-dunder member names in binding order.

        """
        return self._class_members(module_path, qualname)

    def class_operations(
        self,
        module_path: str,
        qualname: str,
        *,
        excluded: AbstractSet[str] = frozenset(),
    ) -> tuple[tuple[str, str], ...]:
        """Return the public functions a class body declares, decoded without import.

        Track function values through decorator calls and their final binding.
        Function attributes and decorator arguments are separate stack values;
        only the applied decorator's imported name is checked against
        ``excluded``. The summary is the first line of the function docstring.

        Returns:
            ``(name, summary)`` per public function, in declaration order.

        Raises:
            TypeError: If control flow prevents decoding the final class bindings.

        """
        body, _ = self._class_statement(module_path, qualname)
        units = self._units(body)
        if body.co_exceptiontable or any(opcode in dis.hasjump for opcode, _ in units):
            msg = (
                f"class {module_path}.{qualname} has control flow that cannot be "
                "decoded without execution"
            )
            raise TypeError(msg)
        op = dis.opmap
        operations: dict[str, str] = {}
        bindings: dict[str, str | tuple[CodeType, bool] | None] = {}
        stack: list[str | tuple[CodeType, bool] | None] = []
        calls = {op["CALL"], op["CALL_KW"], op["CALL_FUNCTION_EX"]}
        for opcode, argument in units:
            if opcode == op["LOAD_NAME"]:
                name = body.co_names[argument]
                route = self._import_route(module_path, name)
                stack.append(bindings.get(name, route[1] if route else name))
            elif opcode == op["STORE_NAME"]:
                name = body.co_names[argument]
                value = stack.pop()
                bindings[name] = value
                self._store_operation(qualname, name, value, operations)
            elif opcode == op["DELETE_NAME"]:
                name = body.co_names[argument]
                bindings.pop(name, None)
                operations.pop(name, None)
            elif opcode in calls:
                self._operation_call(opcode, argument, stack, excluded)
            elif opcode == op["SET_FUNCTION_ATTRIBUTE"]:
                stack[-2:] = stack[-1:]
            elif opcode != op["MAKE_FUNCTION"]:
                self._operation_stack(body, opcode, argument, stack)
        return tuple(operations.items())

    def _store_operation(
        self,
        qualname: str,
        name: str,
        value: str | tuple[CodeType, bool] | None,
        operations: dict[str, str],
    ) -> None:
        """Replace the operation entry with the final class binding."""
        operations.pop(name, None)
        summary = self._function_summary(
            value[0] if isinstance(value, tuple) and not value[1] else None,
            qualname,
            name,
        )
        if summary is not None:
            operations[name] = summary

    @staticmethod
    def _operation_call(
        opcode: int,
        argument: int,
        stack: list[str | tuple[CodeType, bool] | None],
        excluded: AbstractSet[str],
    ) -> None:
        """Apply decorator calls without treating their arguments as decorators."""
        op = dis.opmap
        if opcode == op["CALL_KW"]:
            stack.pop()
        count = 1 + (argument & 1) if opcode == op["CALL_FUNCTION_EX"] else argument
        callee, receiver = stack[-count - 2], stack[-count - 1]
        del stack[-count - 2 :]
        if isinstance(receiver, tuple) and not count:
            blocked = receiver[1] or (isinstance(callee, str) and callee in excluded)
            stack.append((receiver[0], blocked))
        else:
            stack.append(callee if isinstance(callee, str) else None)

    @staticmethod
    def _operation_stack(
        body: CodeType,
        opcode: int,
        argument: int,
        stack: list[str | tuple[CodeType, bool] | None],
    ) -> None:
        """Track names and function code; keep other expression values opaque."""
        op = dis.opmap
        if opcode == op["LOAD_CONST"]:
            value = body.co_consts[argument]
            stack.append((value, False) if isinstance(value, CodeType) else None)
        elif opcode == op["IMPORT_FROM"]:
            stack.append(body.co_names[argument])
        elif opcode == op["LOAD_ATTR"]:
            stack.pop()
            stack.append(body.co_names[argument >> 1])
            if argument & 1:
                stack.append(None)
        elif opcode == op["COPY"]:
            stack.append(stack[-argument])
        elif opcode == op["SWAP"]:
            stack[-1], stack[-argument] = stack[-argument], stack[-1]
        elif opcode in {
            op["RESUME"],
            op["NOP"],
            op["SETUP_ANNOTATIONS"],
            op["COPY_FREE_VARS"],
            op["MAKE_CELL"],
            op["RETURN_CONST"],
        }:
            return
        else:
            FlextLazy._operation_expression(opcode, argument, stack)

    @staticmethod
    def _operation_expression(
        opcode: int,
        argument: int,
        stack: list[str | tuple[CodeType, bool] | None],
    ) -> None:
        """Preserve native stack balance without evaluating expression values."""
        effect = dis.stack_effect(opcode, argument if opcode in dis.hasarg else None)
        if opcode in {dis.opmap["UNPACK_SEQUENCE"], dis.opmap["UNPACK_EX"]}:
            stack.pop()
            stack.extend([None] * (effect + 1))
        else:
            if effect < 0:
                del stack[effect:]
            elif effect > 0:
                stack.extend([None] * effect)
            if stack and not dis.opname[opcode].startswith(("STORE_", "DELETE_")):
                stack[-1] = None

    def class_linearization(
        self,
        parts: Sequence[tuple[str, str]],
        *,
        stop: tuple[str, str] | None = None,
    ) -> tuple[tuple[str, str], ...] | None:
        """Return the C3 order of ``class X(*parts)`` decoded without import.

        Builtin bases end a chain and are left out of the order. The ``stop``
        class remains in the order, but its statement and bases are not decoded.

        Returns:
            The ``(module, qualname)`` classes in resolution order, or
            ``None`` when a class statement or base cannot be decoded.

        """
        orders: dict[tuple[str, str], list[tuple[str, str]]] = {}
        live: dict[tuple[str, str], type] = {}
        active: set[tuple[str, str]] = set()

        def linearize(node: tuple[str, str]) -> list[tuple[str, str]]:
            if node in active:
                msg = f"class {node[0]}.{node[1]} is its own base"
                raise LookupError(msg)
            if node not in orders:
                active.add(node)
                if node in live and node != stop:
                    orders[node] = [
                        (klass.__module__, klass.__qualname__)
                        for klass in live[node].__mro__
                        if klass.__module__ != builtins.__name__
                    ]
                else:
                    resolved = [
                        base
                        for base in (
                            self._class_node(*node, path)
                            for path in (
                                () if node == stop else self._class_bases(*node)
                            )
                        )
                        if base is not None
                    ]
                    bases = [self._class_reference(base) for base in resolved]
                    live.update({
                        (base.__module__, base.__qualname__): base
                        for base in resolved
                        if isinstance(base, type)
                    })
                    orders[node] = [
                        node,
                        *self.c3_merge([*(linearize(base) for base in bases), bases]),
                    ]
                active.discard(node)
            return orders[node]

        try:
            nodes = list(parts)
            return tuple(self.c3_merge([*(linearize(node) for node in nodes), nodes]))
        except (TypeError, LookupError, ImportError, StopIteration):
            return None

    @staticmethod
    def _class_reference(base: tuple[str, str] | type) -> tuple[str, str]:
        """Return the defining module and qualified name of a decoded or live class.

        Returns:
            The class reference used by the C3 linearization.

        """
        return (base.__module__, base.__qualname__) if isinstance(base, type) else base

    @staticmethod
    def _function_summary(
        code: CodeType | None, qualname: str, name: str
    ) -> str | None:
        """Return the summary of a class-owned function bound to a public ``name``.

        Returns:
            The first docstring line (empty when absent), or ``None`` when
            ``code`` is not a function owned by the class or the binding is private.

        """
        if (
            code is None
            or not code.co_flags & inspect.CO_OPTIMIZED
            or code.co_qualname.rpartition(".")[0] != qualname
            or name.startswith("_")
        ):
            return None
        doc = code.co_consts[0] if code.co_consts else None
        lines = doc.strip().splitlines() if isinstance(doc, str) else []
        return lines[0] if lines else ""

    @staticmethod
    def c3_merge[N](sequences: Sequence[Sequence[N]]) -> list[N]:
        """Merge base linearizations by the C3 rule ``type`` applies.

        Returns:
            The merged order.

        Raises:
            TypeError: When the sequences admit no consistent order.

        """
        merged: list[N] = []
        pending = [list(sequence) for sequence in sequences if sequence]
        while pending:
            head = next(
                (
                    sequence[0]
                    for sequence in pending
                    if not any(sequence[0] in other[1:] for other in pending)
                ),
                None,
            )
            if head is None:
                msg = "lazy parts admit no consistent method resolution order"
                raise TypeError(msg)
            merged.append(head)
            pending = [
                rest
                for sequence in pending
                if (rest := sequence[1:] if sequence[0] == head else sequence)
            ]
        return merged

    def _class_node(
        self, module_path: str, qualname: str, base: tuple[str, ...]
    ) -> tuple[str, str] | type | None:
        """Resolve one decoded base to the class statement that defines it.

        A base bound by no statement but already present in a loaded module (a
        facade alias such as ``s``) resolves live from that module; no module is
        imported for it.

        Returns:
            The base's ``(module, qualname)``, the live class, or ``None`` for a
            builtin.

        Raises:
            LookupError: When the base is bound by no class statement, no
                followable ``from`` import and no builtin.

        """
        head, *path = base
        scope = qualname.rpartition(".")[0]
        classes = self._module_classes(module_path)
        local = next(
            (
                name
                for name in (f"{scope}.{head}" if scope else "", head)
                if name in classes and name != qualname
            ),
            None,
        )
        if local is not None:
            return module_path, ".".join((local, *path))
        route = self._import_route(module_path, head)
        if route is None:
            if path or not isinstance(getattr(builtins, head, None), type):
                msg = f"class {module_path}.{qualname} names an undecodable base {head}"
                raise LookupError(msg)
            return None
        target, name = route
        seen = {route}
        while name not in self._module_classes(target):
            found = self._loaded_class(target, name, path)
            if found is not None:
                return found
            route = self._import_route(target, name)
            if route is None or route in seen:
                msg = f"base {target}.{name} is not a decodable class statement"
                raise LookupError(msg)
            seen.add(route)
            target, name = route
        return target, ".".join((name, *path))

    @staticmethod
    def _loaded_class(module_path: str, name: str, path: Sequence[str]) -> type | None:
        """Resolve a class path only through a module already loaded by the runtime.

        Returns:
            The live class, or ``None`` when the loaded path names no class.

        """
        loaded = sys.modules.get(module_path)
        found = getattr(loaded, name, None) if loaded is not None else None
        if not isinstance(found, type):
            return None
        for part in path:
            found = getattr(found, part, None)
        return found if isinstance(found, type) else None


def lazy_namespace(cls: type, parts: Sequence[tuple[str, str]]) -> type:
    """Declare the class-body parts that ``cls`` resolves its members from.

    Returns:
        ``cls`` carrying ``__lazy_parts__``.

    Raises:
        TypeError: When the metaclass of ``cls`` does not resolve lazy parts.

    """
    if not issubclass(type(cls), FlextLazyNamespaceMeta):
        msg = f"{cls.__qualname__} metaclass is not FlextLazyNamespaceMeta"
        raise TypeError(msg)
    for base in cls.__mro__[1:]:
        for name in vars(base).get("__lazy_bound__", ()):
            if name in vars(base):
                delattr(base, name)
        if "__lazy_bound__" in vars(base):
            base.__lazy_bound__ = set()
    cls.__lazy_misses__ = set()
    cls.__lazy_parts__ = tuple(parts)
    return cls


lazy = FlextLazy()
"""Shared ``FlextLazy`` singleton used by package-level lazy exports."""
LAZY_STATE["loader"] = lazy
build_lazy_import_map = lazy.build_map
"""Convenience alias for building flat lazy import maps."""
lazy_getattr = lazy.get
"""Resolve a requested package export through its declared lazy import map."""
lazy_member = lazy.member
"""Convenience alias for declaring one lazy member descriptor."""
resolve_lazy_members = lazy.resolve_members
"""Convenience alias for resolving lazy member names."""
cleanup_submodule_namespace = lazy.cleanup
"""Remove submodule bindings that shadow declared package exports."""
normalize_lazy_imports = lazy.normalize_map
"""Normalize declared lazy imports into the canonical import-map model."""
merge_lazy_imports = lazy.merge
"""Combine lazy import maps through the shared lazy-export owner."""
install_lazy_exports = lazy.install
"""Convenience alias for installing lazy exports into a module."""
defer_lazy_instances = lazy.defer_instances
"""Publish configuration roots as stand-ins built on first attribute read."""
defer_lazy_bases = lazy.defer_bases
"""Deprecated: stand-in bases are resolved at run time; regenerate callers."""

__all__ = (
    "FlextLazy",
    "FlextLazyAttribute",
    "FlextLazyMember",
    "FlextLazyNamespaceMeta",
    "FlextModelMeta",
    "build_lazy_import_map",
    "cleanup_submodule_namespace",
    "defer_lazy_bases",
    "defer_lazy_instances",
    "install_lazy_exports",
    "lazy",
    "lazy_getattr",
    "lazy_member",
    "lazy_namespace",
    "merge_lazy_imports",
    "normalize_lazy_imports",
    "resolve_lazy_members",
)
