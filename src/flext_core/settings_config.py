"""Settings-model configuration surface backed by ``pydantic_settings``.

This module is its own lazy entry: the generated package ``__init__`` maps
``FlextSettingsConfig`` here (PEP 562), so ``pydantic_settings`` loads only on
first access and no facade composes it.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import pydantic_settings


class FlextSettingsConfig:
    """Runtime constructors and annotations for pydantic-settings models."""

    BaseSettings = pydantic_settings.BaseSettings
    EnvSettingsSource = pydantic_settings.EnvSettingsSource
    InitSettingsSource = pydantic_settings.InitSettingsSource
    PydanticBaseSettingsSource = pydantic_settings.PydanticBaseSettingsSource
    SettingsConfigDict = pydantic_settings.SettingsConfigDict
    ForceDecode = pydantic_settings.ForceDecode


__all__: tuple[str, ...] = ("FlextSettingsConfig",)
