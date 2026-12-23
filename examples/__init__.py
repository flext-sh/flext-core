# AUTO-GENERATED FILE — Regenerate with: make check
"""Examples package.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_core.lazy import install_lazy_exports

if TYPE_CHECKING:
    from examples.constants import ExamplesFlextConstants, c
    from examples.ex_01_flext_result_helpers import ExamplesFlextResultAdvancedSections
    from examples.ex_02_flext_settings_helpers import ExamplesFlextSettingsFieldChecks
    from examples.ex_05_flext_mixins import ExamplesFlextMixins
    from examples.ex_06_flext_context import ExamplesFlextContext
    from examples.ex_07_flext_exceptions_helpers import ExamplesFlextExceptionSubclasses
    from examples.ex_08_container_lifecycle import ExamplesFlextContainerLifecycle
    from examples.ex_08_container_registration import ExamplesFlextContainerRegistration
    from examples.ex_08_container_scoped import ExamplesFlextContainerScoped
    from examples.ex_12_registry_flow import ExamplesFlextRegistryFlow
    from examples.ex_12_registry_plugins import ExamplesFlextRegistryPlugins
    from examples.ex_12_registry_support import RegistryLookup
    from examples.models import ExamplesFlextModels, m
    from examples.protocols import ExamplesFlextProtocols, p
    from examples.shared import ExamplesFlextShared
    from examples.typings import t
    from examples.utilities import u
    from flext_core import config, core, d, e, h, r, s, settings, x


_LAZY_IMPORTS: dict[str, str | tuple[str, str]] = {
    "ExamplesFlextConstants": ".constants",
    "ExamplesFlextContainerLifecycle": ".ex_08_container_lifecycle",
    "ExamplesFlextContainerRegistration": ".ex_08_container_registration",
    "ExamplesFlextContainerScoped": ".ex_08_container_scoped",
    "ExamplesFlextContext": ".ex_06_flext_context",
    "ExamplesFlextExceptionSubclasses": ".ex_07_flext_exceptions_helpers",
    "ExamplesFlextMixins": ".ex_05_flext_mixins",
    "ExamplesFlextModels": ".models",
    "ExamplesFlextProtocols": ".protocols",
    "ExamplesFlextRegistryFlow": ".ex_12_registry_flow",
    "ExamplesFlextRegistryPlugins": ".ex_12_registry_plugins",
    "ExamplesFlextResultAdvancedSections": ".ex_01_flext_result_helpers",
    "ExamplesFlextSettingsFieldChecks": ".ex_02_flext_settings_helpers",
    "ExamplesFlextShared": ".shared",
    "RegistryLookup": ".ex_12_registry_support",
    "c": ".constants",
    "config": "flext_core",
    "core": "flext_core",
    "d": "flext_core",
    "e": "flext_core",
    "h": "flext_core",
    "m": ".models",
    "p": ".protocols",
    "r": "flext_core",
    "s": "flext_core",
    "settings": "flext_core",
    "t": ".typings",
    "u": ".utilities",
    "x": "flext_core",
}
__all__ = (
    "ExamplesFlextConstants",
    "ExamplesFlextContainerLifecycle",
    "ExamplesFlextContainerRegistration",
    "ExamplesFlextContainerScoped",
    "ExamplesFlextContext",
    "ExamplesFlextExceptionSubclasses",
    "ExamplesFlextMixins",
    "ExamplesFlextModels",
    "ExamplesFlextProtocols",
    "ExamplesFlextRegistryFlow",
    "ExamplesFlextRegistryPlugins",
    "ExamplesFlextResultAdvancedSections",
    "ExamplesFlextSettingsFieldChecks",
    "ExamplesFlextShared",
    "RegistryLookup",
    "c",
    "config",
    "core",
    "d",
    "e",
    "h",
    "m",
    "p",
    "r",
    "s",
    "settings",
    "t",
    "u",
    "x",
)

install_lazy_exports(__name__, globals(), _LAZY_IMPORTS)
