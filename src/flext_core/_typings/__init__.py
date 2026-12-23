# AUTO-GENERATED FILE — Regenerate with: make check
"""Flext Core. Typings package.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_core.lazy import install_lazy_exports

if TYPE_CHECKING:
    from flext_core._typings.annotateds import FlextTypesAnnotateds
    from flext_core._typings.base import FlextTypingBase
    from flext_core._typings.config import FlextTypingConfig
    from flext_core._typings.core import FlextTypesCore
    from flext_core._typings.lazy import FlextTypesLazy
    from flext_core._typings.pydantic import FlextTypesPydantic, JsonValue
    from flext_core._typings.services import FlextTypesServices
    from flext_core._typings.settings import FlextTypesSettings


_LAZY_IMPORTS: dict[str, str | tuple[str, str]] = {
    "FlextTypesAnnotateds": ".annotateds",
    "FlextTypesCore": ".core",
    "FlextTypesLazy": ".lazy",
    "FlextTypesPydantic": ".pydantic",
    "FlextTypesServices": ".services",
    "FlextTypesSettings": ".settings",
    "FlextTypingBase": ".base",
    "FlextTypingConfig": ".config",
    "JsonValue": ".pydantic",
}
__all__ = (
    "FlextTypesAnnotateds",
    "FlextTypesCore",
    "FlextTypesLazy",
    "FlextTypesPydantic",
    "FlextTypesServices",
    "FlextTypesSettings",
    "FlextTypingBase",
    "FlextTypingConfig",
    "JsonValue",
)

install_lazy_exports(__name__, globals(), _LAZY_IMPORTS)
