"""Service decorated through aliased decorator names.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from functools import cached_property as cp

import flext_core
from flext_core import h, p, s

prop = property


class AliasService(s[bool]):
    """Service whose decorators are aliases of excluded names."""

    @cp
    def cached(self) -> int:
        """Return a cached value."""
        return 1

    @prop
    def size(self) -> int:
        """Return the size."""
        return 1

    @h.query()
    def plain(self) -> p.Result[bool]:
        """Run plainly."""
        return flext_core.r[bool].ok(value=True)


__all__: list[str] = ["AliasService"]
