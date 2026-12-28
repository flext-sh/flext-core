# AUTO-GENERATED FILE — Regenerate with: make check
"""Flext Core. Result package.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_core.lazy import install_lazy_exports

if TYPE_CHECKING:
    from flext_core._result.base import FlextResultBase
    from flext_core._result.behavior import FlextResultBehavior
    from flext_core._result.composition import FlextResultComposition
    from flext_core._result.construction import FlextResultConstruction
    from flext_core._result.transforms import FlextResultTransforms


_LAZY_IMPORTS: dict[str, str | tuple[str, str]] = {
    "FlextResultBase": ".base",
    "FlextResultBehavior": ".behavior",
    "FlextResultComposition": ".composition",
    "FlextResultConstruction": ".construction",
    "FlextResultTransforms": ".transforms",
}
__all__ = (
    "FlextResultBase",
    "FlextResultBehavior",
    "FlextResultComposition",
    "FlextResultConstruction",
    "FlextResultTransforms",
)

install_lazy_exports(__name__, globals(), _LAZY_IMPORTS)
