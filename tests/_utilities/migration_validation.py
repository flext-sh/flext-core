"""Utilities for relocated helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Callable

from tests import p, tm


class TestsFlextUtilitiesMigrationValidation:
    """Utilities for relocated helpers."""

    @staticmethod
    def capture_output[T](
        emit: Callable[[], T], capture: p.Tests.OutputCapture, *, contains: str
    ) -> T:
        """Check native captured output without assuming a configured logging sink.

        Returns:
        The resulting ``T``.

        """
        result = emit()
        captured = capture.readouterr()
        tm.that(captured.out + captured.err, has=contains)
        return result


__all__: list[str] = ["TestsFlextUtilitiesMigrationValidation"]
