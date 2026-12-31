"""Utilities for relocated helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations


class ExamplesFlextUtilitiesEx03FlextLogger:
    """Utilities for relocated helpers."""

    @staticmethod
    def raise_value_error(message: str) -> None:
        """Raise the logged example error.

        Raises:
        ValueError: Always.

        """
        raise ValueError(message)


__all__: list[str] = ["ExamplesFlextUtilitiesEx03FlextLogger"]
