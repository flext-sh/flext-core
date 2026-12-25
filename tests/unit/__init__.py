# AUTO-GENERATED FILE — Regenerate with: make check
"""Tests.unit package.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_core.lazy import install_lazy_exports

if TYPE_CHECKING:
    from tests.unit.test_config_toml_sections import TestsFlextCoreConfigTomlSections
    from tests.unit.test_lazy_namespace import TestsFlextCoreLazyNamespace
    from tests.unit.test_lazy_no_prediscovery import TestsFlextCoreLazyNoPrediscovery
    from tests.unit.test_payload_native_leaves import TestsFlextCorePayloadNativeLeaves
    from tests.unit.test_service_operation_listing import (
        TestsFlextCoreServiceOperationListing,
    )
    from tests.unit.test_service_operation_selection import (
        TestsFlextServiceOperationSelection,
    )
    from tests.unit.test_utilities_models_family import (
        TestsFlextCoreUtilitiesModelsFamily,
    )


_LAZY_IMPORTS: dict[str, str | tuple[str, str]] = {
    "TestsFlextCoreConfigTomlSections": ".test_config_toml_sections",
    "TestsFlextCoreLazyNamespace": ".test_lazy_namespace",
    "TestsFlextCoreLazyNoPrediscovery": ".test_lazy_no_prediscovery",
    "TestsFlextCorePayloadNativeLeaves": ".test_payload_native_leaves",
    "TestsFlextCoreServiceOperationListing": ".test_service_operation_listing",
    "TestsFlextCoreUtilitiesModelsFamily": ".test_utilities_models_family",
    "TestsFlextServiceOperationSelection": ".test_service_operation_selection",
}
__all__ = (
    "TestsFlextCoreConfigTomlSections",
    "TestsFlextCoreLazyNamespace",
    "TestsFlextCoreLazyNoPrediscovery",
    "TestsFlextCorePayloadNativeLeaves",
    "TestsFlextCoreServiceOperationListing",
    "TestsFlextCoreUtilitiesModelsFamily",
    "TestsFlextServiceOperationSelection",
)

install_lazy_exports(__name__, globals(), _LAZY_IMPORTS)
