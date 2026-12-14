"""Service with a ``functools.cache`` method.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import functools

import flext_core
from flext_core import h, p, s


class CacheService(s[bool]):
    """Service whose cached method is no operation."""

    @functools.cache
    def cached(self) -> int:
        """Return a cached value."""
        return 1

    @h.query()
    def plain(self) -> p.Result[bool]:
        """Run plainly."""
        return flext_core.r[bool].ok(value=True)


__all__: list[str] = ["CacheService"]
