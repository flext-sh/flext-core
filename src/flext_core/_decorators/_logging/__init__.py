# AUTO-GENERATED FILE — Regenerate with: make check
"""Flext Core. Decorators. Logging package.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_core.lazy import install_lazy_exports

if TYPE_CHECKING:
    from flext_core._decorators._logging.payloads import FlextDecoratorsLoggingPayloads


_LAZY_IMPORTS: dict[str, str | tuple[str, str]] = {
    "FlextDecoratorsLoggingPayloads": ".payloads",
}
__all__ = ("FlextDecoratorsLoggingPayloads",)

install_lazy_exports(__name__, globals(), _LAZY_IMPORTS)
