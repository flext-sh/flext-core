# AUTO-GENERATED FILE — Regenerate with: make check
"""Tests.unit package.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_core.lazy import install_lazy_exports

if TYPE_CHECKING:
    from tests.unit.test_lazy_no_prediscovery import TestsFlextCoreLazyNoPrediscovery
    from tests.unit.test_utilities_models_family import (
        TestsFlextCoreUtilitiesModelsFamily,
    )


_LAZY_IMPORTS: dict[str, str | tuple[str, str]] = {
    "TestsFlextCoreLazyNoPrediscovery": ".test_lazy_no_prediscovery",
    "TestsFlextCoreUtilitiesModelsFamily": ".test_utilities_models_family",
}
__all__ = (
    "TestsFlextCoreLazyNoPrediscovery",
    "TestsFlextCoreUtilitiesModelsFamily",
)

install_lazy_exports(__name__, globals(), _LAZY_IMPORTS)
