"""Public result type. See ADR-001 for the error propagation contract.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Never, override

from flext_core._result import FlextResultComposition

if TYPE_CHECKING:
    from flext_core import p, t


class FlextResult[T](FlextResultComposition[T]):
    """Carry a typed success value or a failure with its original cause."""

    @override
    def _as_result(self) -> p.Result[T]:
        """Expose the result protocol to inherited operations.

        Returns:
            This instance without copying its payload or exception.

        """
        return self

    @staticmethod
    @override
    def _create_success[V](value: V) -> p.Result[V]:
        """Bind the success type to the new payload.

        Returns:
            A validated result carrying the value.

        """
        return FlextResult[V].create_success(value)

    @staticmethod
    @override
    def _create_failure(
        error: str,
        error_code: str | None,
        error_data: t.JsonDict | None,
        exception: BaseException | None,
    ) -> p.Result[Never]:
        """Build a result without a success payload.

        Returns:
            A failure preserving its code, context and exception.

        """
        return FlextResult[Never].create_failure(
            error, error_code, error_data, exception
        )


r = FlextResult

__all__ = ["FlextResult", "r"]
