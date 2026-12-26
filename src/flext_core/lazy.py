"""PEP 562 lazy export helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from functools import cached_property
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

    class DeprecatedExport[Source, Value]:
        """Resolve a temporary adapter once, warning on each legacy access."""

        name: str

        def __init__(
            self, replacement: str, adapt: Callable[[str, Source], Value]
        ) -> None:
            """Declare the public replacement and its compatibility conversion."""
            self.export, self.member = replacement.split(".")
            self.adapt = adapt

        def __set_name__(self, owner: type, name: str) -> None:
            """Retain the alias name from its original declaration."""
            self.name = name

        def __get__[T](self, instance: T | None, owner: type[T]) -> Value:
            """Resolve the replacement through the package's installed export map.

            Returns:
                The cached adapter for the original contract.

            """
            warn(
                f"compat: {self.name} -> {self.export}.{self.member}. "
                f"Use from {__package__} import {self.export}. "
                "Removal within seven days of publication.",
                DeprecationWarning,
                stacklevel=2,
            )
            return self._alias

        @cached_property
        def _alias(self) -> Value:
            target = getattr(lazy.load(__spec__.parent), self.export)
            return self.adapt(self.name, getattr(target, self.member))


lazy = FlextLazy()
"""Shared lazy owner used by package-level exports: the single runtime owner."""


__all__ = ("FlextLazy", "install_lazy_exports", "lazy")
