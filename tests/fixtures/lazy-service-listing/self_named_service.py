"""Service named like the imported service it derives from.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import h, p, r

from .root_service import RootService


class RootService(RootService):
    """Service whose base is evaluated before its own name is stored."""

    @h.query()
    def own_op(self) -> p.Result[bool]:
        """Run the self-named service operation."""
        return r[bool].ok(value=True)


__all__: list[str] = ["RootService"]
