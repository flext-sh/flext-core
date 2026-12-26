"""CQRS handler that runs one callable.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import override

from flext_core import c, p, r, t
from flext_core._handlers import FlextHandlersPipeline


class FlextHandlersCallable(FlextHandlersPipeline[t.Scalar, t.Scalar]):
    """Handler that runs one callable; declared once, not on each creation."""

    _handler_fn: p.ScalarHandler

    def __init__(
        self, *, handler_fn: p.ScalarHandler, settings: p.HandlerConfig
    ) -> None:
        """Bind the callable to this handler's settings."""
        super().__init__(settings=settings)
        self._handler_fn = handler_fn

    @override
    def handle(self, message: t.Scalar) -> p.Result[t.Scalar]:
        """Execute the wrapped callable.

        Returns:
            The resulting ``p.Result[t.Scalar]``.

        """
        try:
            result = self._handler_fn(message)
            return result if isinstance(result, p.Result) else r[t.Scalar].ok(result)
        except c.EXC_BROAD_RUNTIME as exc:
            return r[t.Scalar].fail_op("execute callable handler", exc)


__all__: list[str] = ["FlextHandlersCallable"]
