# AUTO-GENERATED FILE — Regenerate with: make check
"""Flext Core. Services package.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_core.lazy import install_lazy_exports

if TYPE_CHECKING:
    from flext_core._services.dispatcher import FlextServiceDispatcher
    from flext_core._services.registry import FlextServiceRegistry


_LAZY_IMPORTS: dict[str, str | tuple[str, str]] = {
    "FlextServiceDispatcher": ".dispatcher",
    "FlextServiceRegistry": ".registry",
}
__all__ = ("FlextServiceDispatcher", "FlextServiceRegistry")

install_lazy_exports(__name__, globals(), _LAZY_IMPORTS)
