"""Utilities for relocated helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations


class TestsFlextUtilitiesServiceRegistrationSpec:
    """Utilities for relocated helpers."""

    @staticmethod
    def factory() -> str:
        return "factory-value"


__all__: list[str] = ["TestsFlextUtilitiesServiceRegistrationSpec"]
