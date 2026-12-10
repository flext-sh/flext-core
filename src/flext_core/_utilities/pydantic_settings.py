"""Pydantic-settings runtime adapter exported via FlextUtilities.

Thin adapter over ``pydantic_settings``. The module imports the library at top
level and exposes its names as class attributes so the package's lazy
``__init__`` (PEP 562) loads the library only on first access.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import pydantic_settings


class FlextUtilitiesPydanticSettings:
    """Lazy adapter for pydantic_settings; not composed by any facade."""

    BaseSettings = pydantic_settings.BaseSettings
    EnvSettingsSource = pydantic_settings.EnvSettingsSource
    SettingsConfigDict = pydantic_settings.SettingsConfigDict
    InitSettingsSource = pydantic_settings.InitSettingsSource
    PydanticBaseSettingsSource = pydantic_settings.PydanticBaseSettingsSource
    ForceDecode = pydantic_settings.ForceDecode
