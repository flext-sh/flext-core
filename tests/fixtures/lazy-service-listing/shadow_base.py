"""Service base declaring operations a child shadows.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import h, p, r, s


class ShadowBase(s[bool]):
    """Service base with an operation a child turns into a property."""

    @h.query()
    def status(self) -> p.Result[bool]:
        """Report readiness."""
        return r[bool].ok(value=True)

    @h.query()
    def kept(self) -> p.Result[bool]:
        """Stay an operation."""
        return r[bool].ok(value=True)


__all__: list[str] = ["ShadowBase"]
