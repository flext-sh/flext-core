"""Utilities for relocated helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from examples import m


class ExamplesFlextUtilitiesEx07FlextExceptions:
    """Utilities for relocated helpers."""

    @staticmethod
    def raise_value_error() -> None:
        """Raise the style example error.

        Raises:
        ValueError: Always.

        """
        raise ValueError(m.Examples.ErrorMessages.BOOM)


__all__: list[str] = ["ExamplesFlextUtilitiesEx07FlextExceptions"]
