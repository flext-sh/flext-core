"""Service written against the facade alias with a subscripted base.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import flext_core
from flext_core import h, p, s


class FacadeService(s[bool]):
    """Service whose base is the subscripted facade alias."""

    @h.query()
    def ping(self) -> p.Result[bool]:
        """Answer the ping."""
        return flext_core.r[bool].ok(value=True)


__all__: list[str] = ["FacadeService"]
