"""Utilities for relocated helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from tests import p, r


class TestsFlextUtilitiesPublicApiContract:
    """Utilities for relocated helpers."""

    @staticmethod
    def increment_step(value: int) -> p.Result[int]:
        """Fallible increment used to exercise ``flat_map`` bindings.

        Returns:
        The resulting ``p.Result[int]``.

        """
        return r[int].ok(value + 1)


__all__: list[str] = ["TestsFlextUtilitiesPublicApiContract"]
