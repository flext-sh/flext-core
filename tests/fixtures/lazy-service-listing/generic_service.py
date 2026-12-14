"""Service declared with PEP 695 type parameters and a subscripted base.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import flext_core
from flext_core import h, p, s


class GenericService[T](s[T]):
    """Service whose base is subscripted with its own type parameter."""

    @h.query()
    def generic_op(self) -> p.Result[bool]:
        """Run the generic operation."""
        return flext_core.r[bool].ok(value=True)


__all__: list[str] = ["GenericService"]
