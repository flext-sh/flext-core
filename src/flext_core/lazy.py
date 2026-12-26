"""PEP 562 lazy export helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from warnings import warn

from flext_core.flextlazy_exports import FlextLazyExports

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from flext_core import t


def install_lazy_exports(
    module_name: str,
    module_globals: t.ModuleGlobals,
    lazy_imports: t.LazyImportMap,
    *,
    public_exports: Sequence[str] | None = None,
) -> t.LazyExportHooks:
    """Install PEP 562 hooks without resolving any declared export.

    Returns:
        The installed attribute lookup and directory hooks.

    """
    return lazy.install(
        module_name,
        module_globals,
        lazy_imports,
        public_exports=public_exports,
    )


class FlextLazy(FlextLazyExports):
    """Public owner of the package exports every generated initializer installs."""

    @staticmethod
    def deprecated_export(
        old: str, replacement: str
    ) -> Callable[..., t.ModuleGlobalValue]:
        """Resolve a retired name only when a caller consumes its value.

        Returns:
            The native class or operation from the package export map.

        """
        export, member = replacement.split(".")
        warn(
            f"compat: {old} -> {replacement}. Use from {__package__} import {export}. "
            "Removal within seven days of publication.",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(getattr(lazy.load(__spec__.parent), export), member)


lazy = FlextLazy()
"""Shared lazy owner used by package-level exports: the single runtime owner."""


__all__ = ("FlextLazy", "install_lazy_exports", "lazy")
