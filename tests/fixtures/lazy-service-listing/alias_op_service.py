"""Service binding members by alias, annotation and property accessor.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import flext_core
from flext_core import h, p, s


class AliasOpService(s[bool]):
    """Service whose alias of an operation is an operation too."""

    limit: int = 3

    @property
    def size(self) -> int:
        """Return the size."""
        return self.limit

    @size.setter
    def size(self, value: int) -> None:
        """Set the size."""
        self.limit = value

    @h.query()
    def run_report(self) -> p.Result[bool]:
        """Run the report."""
        return flext_core.r[bool].ok(value=True)

    generate_report = run_report
    measured = size


__all__: list[str] = ["AliasOpService"]
