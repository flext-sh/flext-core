"""Types of the pydantic-settings base, loaded only when one of them is read.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import FlextSettingsConfig


class FlextTypesSettings:
    """Settings base, its configuration dictionary and its sources."""

    type SettingsConfigDict = FlextSettingsConfig.SettingsConfigDict
    type PydanticBaseSettings = FlextSettingsConfig.BaseSettings
    type PydanticBaseSettingsSource = FlextSettingsConfig.PydanticBaseSettingsSource


__all__: list[str] = ["FlextTypesSettings"]
