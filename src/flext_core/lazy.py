"""PEP 562 lazy export helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import builtins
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
    from collections.abc import Sequence


class FlextLazy(FlextLazyExports):
    """Public lazy export facade."""

    def class_members(self, module_path: str, qualname: str) -> tuple[str, ...]:
        """Return the member names a class body stores, decoded without import.

        Returns:
            The non-dunder member names in binding order.

        """
        return self._class_members(module_path, qualname)

    def class_linearization(
        self, parts: Sequence[tuple[str, str]]
    ) -> tuple[tuple[str, str], ...] | None:
        """Return the C3 order of ``class X(*parts)`` decoded without import.

        Builtin bases end a chain and are left out of the order.

        Returns:
            The ``(module, qualname)`` classes in resolution order, or
            ``None`` when a class statement or base cannot be decoded.

        """
        orders: dict[tuple[str, str], list[tuple[str, str]]] = {}
        active: set[tuple[str, str]] = set()

        def linearize(node: tuple[str, str]) -> list[tuple[str, str]]:
            if node in active:
                msg = f"class {node[0]}.{node[1]} is its own base"
                raise LookupError(msg)
            if node not in orders:
                active.add(node)
                bases = [
                    base
                    for base in (
                        self._class_node(*node, path)
                        for path in self._class_bases(*node)
                    )
                    if base is not None
                ]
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
    ) -> tuple[str, str] | None:
        """Resolve one decoded base to the class statement that defines it.

        Returns:
            The base's ``(module, qualname)``, or ``None`` for a builtin.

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
