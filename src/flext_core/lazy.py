"""PEP 562 lazy export helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_core.flextlazy_attribute import FlextLazyAttribute
from flext_core.flextlazy_exports import FlextLazyExports
from flext_core.flextlazy_member import FlextLazyMember
from flext_core.flextlazy_namespace import FlextLazyNamespaceMeta, FlextModelMeta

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
    cls.__lazy_parts__ = tuple(parts)
    return cls


lazy = FlextLazy()
"""Shared ``FlextLazy`` singleton used by package-level lazy exports."""
FlextLazyNamespaceMeta.loader = lazy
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
