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

        A member counts when the body holds a function code object of that name
        whose last binding carries no decorator named in ``excluded`` (the
        decorator names are the loads between the previous store and the
        function); the summary is the first docstring line read from the code
        object (``co_consts[0]``), empty when absent.

        Returns:
            ``(name, summary)`` per public function, in declaration order.

        """
        body, _ = self._class_statement(module_path, qualname)
        op = dis.opmap
        operations: dict[str, str] = {}
        decorators = list[str]()
        pending: CodeType | None = None
        for opcode, argument in self._units(body):
            if opcode == op["LOAD_NAME"]:
                decorators.append(body.co_names[argument])
            elif opcode == op["LOAD_ATTR"] and decorators:
                decorators[-1] = body.co_names[argument >> 1]
            elif opcode == op["LOAD_CONST"] and isinstance(
                body.co_consts[argument], CodeType
            ):
                pending = body.co_consts[argument]
            elif opcode == op["STORE_NAME"]:
                name = body.co_names[argument]
                operations.pop(name, None)
                summary = self._function_summary(pending, qualname, name)
                if summary is not None and excluded.isdisjoint(decorators):
                    operations[name] = summary
                decorators, pending = list[str](), None
        return tuple(operations.items())

    def class_linearization(
        self,
        parts: Sequence[tuple[str, str]],
        *,
        stop: tuple[str, str] | None = None,
    ) -> tuple[tuple[str, str], ...] | None:
        """Return the C3 order of ``class X(*parts)`` decoded without import.

        Builtin bases end a chain and are left out of the order; so does the
        ``stop`` class, whose own statement is never decoded.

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
                    bases = [
                        (base.__module__, base.__qualname__)
                        if isinstance(base, type)
                        else base
                        for base in resolved
                    ]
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
    def _function_summary(
        code: CodeType | None, qualname: str, name: str
    ) -> str | None:
        """Return the summary of a public function body bound to ``name``.

        Returns:
            The first docstring line (empty when absent), or ``None`` when
            ``code`` is no public function body of that name in the class.

        """
        if (
            code is None
            or code.co_name != name
            or not code.co_flags & inspect.CO_OPTIMIZED
            or code.co_qualname != f"{qualname}.{name}"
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
            loaded = sys.modules.get(target)
            found = getattr(loaded, name, None) if loaded is not None else None
            if isinstance(found, type):
                for part in path:
                    found = getattr(found, part, None)
                if isinstance(found, type):
                    return found
            route = self._import_route(target, name)
            if route is None or route in seen:
                msg = f"base {target}.{name} is not a decodable class statement"
                raise LookupError(msg)
            seen.add(route)
            target, name = route
        return target, ".".join((name, *path))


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
