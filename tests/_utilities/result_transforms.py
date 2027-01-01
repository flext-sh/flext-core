"""Utilities for relocated helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations


class TestsFlextUtilitiesResultTransforms:
    """Utilities for relocated helpers."""

    @staticmethod
    def floor_divide(dividend: int, divisor: int) -> int:
        """Divide two integers, raising ``ZeroDivisionError`` when the divisor is zero.

        Returns:
        The resulting ``int``.

        """
        return dividend // divisor


__all__: list[str] = ["TestsFlextUtilitiesResultTransforms"]
