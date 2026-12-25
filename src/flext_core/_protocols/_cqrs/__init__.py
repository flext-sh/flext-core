# AUTO-GENERATED FILE — Regenerate with: make check
"""Flext Core. Protocols. Cqrs package.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_core.lazy import install_lazy_exports

if TYPE_CHECKING:
    from flext_core._protocols._cqrs.pagination import FlextProtocolsCqrsPagination


_LAZY_IMPORTS: dict[str, str | tuple[str, str]] = {
    "FlextProtocolsCqrsPagination": ".pagination",
}
__all__ = ("FlextProtocolsCqrsPagination",)

install_lazy_exports(__name__, globals(), _LAZY_IMPORTS)
