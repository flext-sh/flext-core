"""Services decorated by module-local functions named like declared decorators.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from flext_core import h, p, r, s

if TYPE_CHECKING:
    from collections.abc import Callable


def query(function: Callable[..., int]) -> Callable[..., int]:
    """Cache ``function`` like ``functools.lru_cache``."""
    return functools.lru_cache(function)


def cache(function: Callable[..., p.Result[bool]]) -> Callable[..., p.Result[bool]]:
    """Return ``function`` unchanged."""
    return function


class QueryService(s[bool]):
    """Service whose ``query`` decorator caches instead of declaring a query."""

    @query
    def size(self) -> int:
        """Return the size."""
        return 1

    @h.query()
    def plain(self) -> p.Result[bool]:
        """Run plainly."""
        return r[bool].ok(value=True)


class LocalCacheService(s[bool]):
    """Service whose ``cache`` decorator keeps the plain function."""

    @cache
    @h.query()
    def counted(self) -> p.Result[bool]:
        """Count once."""
        return r[bool].ok(value=True)


__all__: list[str] = ["LocalCacheService", "QueryService"]
