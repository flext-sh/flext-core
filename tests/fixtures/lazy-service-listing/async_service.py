"""Service whose operation is asynchronous.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import h, p, r, s


class AsyncService(s[bool]):
    """Service with an ``async def`` operation."""

    @h.query()
    async def fetch(self) -> p.Result[bool]:
        """Fetch asynchronously."""
        return r[bool].ok(value=True)


__all__: list[str] = ["AsyncService"]
