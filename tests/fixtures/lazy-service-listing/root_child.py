"""Service deriving from a decoded-root service of another module.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import flext_core
from flext_core import h, p

from .root_service import RootService


class RootChild(RootService):
    """Service adding one operation below the decoded root."""

    @h.query()
    def child_op(self) -> p.Result[bool]:
        """Run the child operation."""
        return flext_core.r[bool].ok(value=True)


__all__: list[str] = ["RootChild"]
