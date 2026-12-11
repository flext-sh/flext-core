"""PEP 562 lazy export helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any


def install_lazy_exports(
    module_name: str,
    module_globals: MutableMapping[str, Any],
    lazy_imports: Mapping[str, str | tuple[str, str]],
    *,
    public_exports: object = None,
    deferred_members: object = None,
    **_kwargs: object,
) -> tuple[Any, Any]:
    """Install a pure export map (name to module); reads and imports nothing."""
    from flext_core._utilities.lazy import FlextUtilitiesLazy

    return FlextUtilitiesLazy.install_lazy_exports(module_name, module_globals, lazy_imports)


class _LazyState:
    """Minimal lazy owner: no stand-ins, no pre-discovery."""

    @property
    def discovery_stats(self) -> dict[str, int]:
        """Return the stand-in census, always zero."""
        return {"standins": 0}


lazy = _LazyState()
"""Shared lazy owner used by package-level exports."""

LAZY_STATE: dict[str, object] = {}
"""Empty lazy state: nothing is cached across installs."""


def lazy_invalidate(module_name: str) -> None:
    """Accept a module name and invalidate nothing (no caches exist)."""
    del module_name


__all__ = (
    "LAZY_STATE",
    "install_lazy_exports",
    "lazy",
    "lazy_invalidate",
)
