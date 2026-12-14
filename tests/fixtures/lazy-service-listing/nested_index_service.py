"""Service whose base index is a subscript.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import flext_core
from flext_core import h, p, s


class NestedIndexService(s[dict[str, int]]):
    """Service whose base index is itself subscripted."""

    @h.query()
    def nested_op(self) -> p.Result[bool]:
        """Run the nested operation."""
        return flext_core.r[bool].ok(value=True)


__all__: list[str] = ["NestedIndexService"]
