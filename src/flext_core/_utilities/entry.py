"""Utilities for relocated helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Mapping


class FlextUtilitiesEntry:
    """Utilities for relocated helpers."""

    @staticmethod
    def describe(value: object) -> str:
        """Describe one input value for a schema refusal message.

        Returns:
        A short description such as ``text 'many'``, ``number 12`` or ``list``.

        """
        if isinstance(value, str):
            return f"text {value!r}"
        if isinstance(value, bool):
            return f"flag {str(value).lower()}"
        if isinstance(value, (int, float)):
            return f"number {value}"
        if isinstance(value, Mapping):
            return "map"
        if isinstance(value, (list, tuple)):
            return "list"
        return type(value).__name__


__all__: list[str] = ["FlextUtilitiesEntry"]
