"""Utilities for relocated helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Callable

from tests import p, r


class TestsFlextUtilitiesUtilitiesReliability:
    """Utilities for relocated helpers."""

    @staticmethod
    def raising_value_operation(exc: Exception) -> Callable[[], int]:
        """Build a plain-value operation that raises ``exc`` on every call.

        Returns:
        The resulting ``Callable[[], int]``.

        """

        def op() -> int:
            raise exc

        return op

    @staticmethod
    def raising_result_operation(exc: Exception) -> Callable[[], p.Result[int]]:
        """Build a Result-returning operation that raises ``exc`` on every call.

        Returns:
        The resulting ``Callable[[], p.Result[int]]``.

        """

        def op() -> p.Result[int]:
            raise exc

        return op

    @staticmethod
    def counting_operation(
        fail_before: int,
        success_value: int,
    ) -> tuple[Callable[[], p.Result[int]], list[int]]:
        """Build an operation that fails ``fail_before`` times then succeeds.

        Returns the operation plus the shared attempts log so callers can assert how
        many times the public ``retry`` contract invoked the operation.

        Returns:
        The resulting ``tuple[Callable[[], p.Result[int]], list[int]]``.

        """
        attempts: list[int] = []

        def op() -> p.Result[int]:
            attempts.append(len(attempts))
            if len(attempts) >= fail_before:
                return r[int].ok(success_value)
            return r[int].fail("transient")

        return op, attempts


__all__: list[str] = ["TestsFlextUtilitiesUtilitiesReliability"]
