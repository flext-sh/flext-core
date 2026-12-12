# AUTO-GENERATED FILE — Regenerate with: make check
"""Flext Core. Decorators package.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_core.lazy import install_lazy_exports

if TYPE_CHECKING:
    from flext_core._decorators.base import FlextDecoratorsBase
    from flext_core._decorators.combined import FlextDecoratorsCombined
    from flext_core._decorators.logging import FlextDecoratorsLogging
    from flext_core._decorators.railway import FlextDecoratorsRailway
    from flext_core._decorators.runtime import FlextDecoratorsRuntime


_LAZY_IMPORTS: dict[str, str | tuple[str, str]] = {
    "FlextDecoratorsBase": ".base",
    "FlextDecoratorsCombined": ".combined",
    "FlextDecoratorsLogging": ".logging",
    "FlextDecoratorsRailway": ".railway",
    "FlextDecoratorsRuntime": ".runtime",
}
__all__ = (
    "FlextDecoratorsBase",
    "FlextDecoratorsCombined",
    "FlextDecoratorsLogging",
    "FlextDecoratorsRailway",
    "FlextDecoratorsRuntime",
)

install_lazy_exports(__name__, globals(), _LAZY_IMPORTS)
