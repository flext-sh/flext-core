"""PEP 562 lazy export helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence
from typing import Any, TypeAliasType
from warnings import warn

from flext_core.flextlazy_exports import FlextLazyExports


def install_lazy_exports(
    module_name: str,
    module_globals: MutableMapping[str, Any],
    lazy_imports: Mapping[str, str | tuple[str, str]],
    *,
    public_exports: Sequence[str] | None = None,
) -> tuple[Any, Any]:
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

    class DeprecatedType:
        """Forward a retired type to a public package export on first use."""

        name: str

        def __init__(self, export: str, member: str) -> None:
            """Identify the public owner and the member replacing the alias."""
            self.export = export
            self.member = member

        def __set_name__(self, owner: type, name: str) -> None:
            """Retain the alias name from its original declaration."""
            self.name = name

        def __get__[T](self, instance: T | None, owner: type[T]) -> TypeAliasType:
            """Resolve the replacement through the package's installed export map.

            Returns:
                The original alias contract with the replacement's native type.

            """
            warn(
                f"compat: t.{self.name} -> {self.export}.{self.member}. "
                f"Use from {__package__} import {self.export}. "
                "Removal within seven days of publication.",
                DeprecationWarning,
                stacklevel=2,
            )
            target = getattr(lazy.load(__name__.rpartition(".")[0]), self.export)
            return TypeAliasType(self.name, getattr(target, self.member))


lazy = FlextLazy()
"""Shared lazy owner used by package-level exports: the single runtime owner."""


__all__ = ("FlextLazy", "install_lazy_exports", "lazy")
