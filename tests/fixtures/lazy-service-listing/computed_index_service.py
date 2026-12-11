"""Service whose base index is a method call, never decodable.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import h, p, r, s

_KINDS: dict[str, type] = {"flag": bool}


class ComputedIndexService(s[_KINDS.get("flag")]):
    """Service whose base index is computed by a call."""

    @h.query()
    def computed_op(self) -> p.Result[bool]:
        """Run the computed operation."""
        return r[bool].ok(value=True)


__all__: list[str] = ["ComputedIndexService"]
