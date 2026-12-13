"""Service whose base index is a subscript.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import h, p, r, s


class NestedIndexService(s[dict[str, int]]):
    """Service whose base index is itself subscripted."""

    @h.query()
    def nested_op(self) -> p.Result[bool]:
        """Run the nested operation."""
        return r[bool].ok(value=True)


__all__: list[str] = ["NestedIndexService"]
