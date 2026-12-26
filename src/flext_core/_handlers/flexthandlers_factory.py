"""Bind callables to validated CQRS handler settings.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import c, m, p, t
from flext_core._handlers import FlextHandlersCallable, FlextHandlersPipeline


class FlextHandlersFactory[MessageT_contra, ResultT](
    FlextHandlersPipeline[MessageT_contra, ResultT],
):
    """Create independent handlers from scalar operations."""

    @staticmethod
    def create_from_callable(
        handler_callable: p.ScalarHandler,
        handler_name: str | None = None,
        handler_type: c.HandlerType | None = None,
        handler_config: p.HandlerConfig | None = None,
    ) -> p.Handler[t.Scalar, t.Scalar]:
        """Create a handler instance from a callable function.

        Factory method that wraps a callable function in a h instance,
        enabling the use of simple functions as CQRS handlers.

        Args:
            handler_callable: Callable that takes a message and returns result
            handler_name: Optional handler name (defaults to function name)
            handler_type: Optional handler type (command, query, event)
            handler_config: Optional validated handler configuration

        Returns:
            p.Handler[t.Scalar, t.Scalar]: Handler instance wrapping the callable

        Example:
            >>> def my_handler(msg: str) -> p.Result[str]:
            ...     return r[str].ok(f"processed_{msg}")
            >>> handler = FlextHandlers.create_from_callable(my_handler)
            >>> result = handler.handle("test")

        """
        if handler_config is not None:
            return FlextHandlersCallable(
                handler_fn=handler_callable, settings=handler_config
            )
        resolved_type = handler_type or c.HandlerType.COMMAND
        resolved_name: str = handler_name or str(
            getattr(handler_callable, "__name__", "unknown_handler"),
        )
        settings = m.HandlerConfig(
            handler_id=f"callable_{id(handler_callable)}",
            handler_name=resolved_name,
            handler_type=resolved_type,
            handler_mode=resolved_type,
        )
        return FlextHandlersCallable(handler_fn=handler_callable, settings=settings)


__all__: list[str] = ["FlextHandlersFactory"]
