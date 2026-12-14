"""Service base declaring operations a child shadows.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import flext_core
from flext_core import h, p, s


class ShadowBase(s[bool]):
    """Service base with an operation a child turns into a property."""

    @h.query()
    def status(self) -> p.Result[bool]:
        """Report readiness."""
        return flext_core.r[bool].ok(value=True)

    @h.query()
    def kept(self) -> p.Result[bool]:
        """Stay an operation."""
        return flext_core.r[bool].ok(value=True)


__all__: list[str] = ["ShadowBase"]
