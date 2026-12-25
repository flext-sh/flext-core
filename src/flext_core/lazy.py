"""PEP 562 lazy export helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence
from typing import Any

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


lazy = FlextLazy()
"""Shared lazy owner used by package-level exports: the single runtime owner."""


__all__ = ("FlextLazy", "install_lazy_exports", "lazy")
