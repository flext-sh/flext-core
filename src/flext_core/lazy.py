"""PEP 562 lazy export helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core.flextlazy_exports import FlextLazyExports


class FlextLazy(FlextLazyExports):
    """Public lazy export facade.

    A package export resolves on its first access through ``get``: the module
    is imported by ``load`` and the real attribute is read. No bytecode, source
    or class body is read, and no stand-in is published.
    """


lazy = FlextLazy()
"""Shared ``FlextLazy`` singleton used by package-level lazy exports."""
install_lazy_exports = lazy.install
"""Install a pure export map (name to module); reads and imports nothing."""

__all__ = (
    "FlextLazy",
    "install_lazy_exports",
    "lazy",
)
