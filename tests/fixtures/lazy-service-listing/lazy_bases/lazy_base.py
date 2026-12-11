"""Service base a lazy package re-exports.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import h, p, r
from flext_core.service import FlextService


class LazyBase(FlextService[bool]):
    """Service base reached only through the package's lazy export map."""

    @h.query()
    def lazy_op(self) -> p.Result[bool]:
        """Run the lazily exported operation."""
        return r[bool].ok(value=True)


__all__: list[str] = ["LazyBase"]
