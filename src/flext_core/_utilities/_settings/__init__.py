# AUTO-GENERATED FILE — Regenerate with: make check
"""Flext Core. Utilities. Settings package.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_core.lazy import install_lazy_exports

if TYPE_CHECKING:
    from flext_core._utilities._settings.environment import (
        FlextUtilitiesSettingsEnvironment,
    )
    from flext_core._utilities._settings.runtime import FlextUtilitiesSettingsRuntime


_LAZY_IMPORTS: dict[str, str | tuple[str, str]] = {
    "FlextUtilitiesSettingsEnvironment": ".environment",
    "FlextUtilitiesSettingsRuntime": ".runtime",
}
__all__ = ("FlextUtilitiesSettingsEnvironment", "FlextUtilitiesSettingsRuntime")

install_lazy_exports(__name__, globals(), _LAZY_IMPORTS)
