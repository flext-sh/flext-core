"""Service whose PEP 695 type parameter is also used in its body.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import flext_core
from flext_core import h, p, s


class CellGenericService[T](s[T]):
    """Service whose body reads its type parameter, which makes it a cell."""

    @h.query()
    def cell_op(self) -> p.Result[bool]:
        """Run the cell operation."""
        return flext_core.r[bool].ok(value=T.__name__ == "T")


__all__: list[str] = ["CellGenericService"]
