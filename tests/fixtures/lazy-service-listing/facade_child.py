"""Service deriving from a facade-based service of another module.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import flext_core
from flext_core import h, p

from .facade_service import FacadeService


class FacadeChild(FacadeService):
    """Service adding one operation to the facade-based service."""

    @h.query()
    def pong(self) -> p.Result[bool]:
        """Answer the pong."""
        return flext_core.r[bool].ok(value=True)


__all__: list[str] = ["FacadeChild"]
