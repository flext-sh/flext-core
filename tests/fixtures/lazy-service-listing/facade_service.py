"""Service written against the facade alias with a subscripted base.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import h, p, r, s


class FacadeService(s[bool]):
    """Service whose base is the subscripted facade alias."""

    @h.query()
    def ping(self) -> p.Result[bool]:
        """Answer the ping."""
        return r[bool].ok(value=True)


__all__: list[str] = ["FacadeService"]
