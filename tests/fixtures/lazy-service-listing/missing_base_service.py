"""Service whose base names no class statement, never decodable.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import h, p, r

from .shadow_base import MissingBase


class MissingBaseService(MissingBase):
    """Service deriving from a name its source module never declares."""

    @h.query()
    def missing_op(self) -> p.Result[bool]:
        """Run the missing operation."""
        return r[bool].ok(value=True)


__all__: list[str] = ["MissingBaseService"]
