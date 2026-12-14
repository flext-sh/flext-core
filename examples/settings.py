"""Example 04 settings models.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import examples
from examples import m
from flext_core import FlextSettings


class ExamplesFlextSettings(FlextSettings):
    """Application settings model for settings examples."""

    api_timeout: float = m.Field(
        default_factory=lambda: examples.c.DEFAULT_TIMEOUT_SECONDS,
        gt=0,
    )

    service_name: str = m.Field(
        default_factory=lambda: "example-service",
        description="Service name for application",
    )
    feature_enabled: bool = m.Field(
        default_factory=lambda: True,
        description="Feature enable flag",
    )
