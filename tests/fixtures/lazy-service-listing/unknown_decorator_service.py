"""Service whose operation carries a decorator the listing cannot classify.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Callable

from flext_core import p, r, s


def traced[F: Callable[..., object]](func: F) -> F:
    """Return ``func`` unchanged."""
    return func


class UnknownDecoratorService(s[bool]):
    """Service whose decorator is neither an operation nor a non-operation one."""

    @traced
    def run(self) -> p.Result[bool]:
        """Run the operation."""
        return r[bool].ok(value=True)


__all__: list[str] = ["UnknownDecoratorService"]
