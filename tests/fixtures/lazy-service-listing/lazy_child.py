"""Service whose base a lazy package re-exports.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import h, p, r

from .lazy_bases import LazyBase


class LazyChild(LazyBase):
    """Service adding one operation below the lazily exported base."""

    @h.query()
    def child_op(self) -> p.Result[bool]:
        """Run the child operation."""
        return r[bool].ok(value=True)


__all__: list[str] = ["LazyChild"]
