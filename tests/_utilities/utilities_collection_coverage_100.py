"""Utilities for relocated helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Callable


class TestsFlextUtilitiesUtilitiesCollectionCoverage100:
    """Utilities for relocated helpers."""

    @staticmethod
    def is_same(expected: object) -> Callable[[object], bool]:
        """Build a typed identity predicate for ``tm.that(where=...)``.

        Returns:
        The resulting ``Callable[[object], bool]``.

        """

        def matches(candidate: object) -> bool:
            return candidate is expected

        return matches


__all__: list[str] = ["TestsFlextUtilitiesUtilitiesCollectionCoverage100"]
