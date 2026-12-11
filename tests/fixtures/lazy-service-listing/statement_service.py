"""Service whose body holds a comprehension and a ``try`` before its members.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import ClassVar

from flext_core import h, p, r, s


class StatementService(s[bool]):
    """Service whose body statements precede a property and an operation."""

    squares: ClassVar[list[int]] = [n * n for n in (0, 1, 2)]
    try:
        limit: ClassVar[int] = 3
    except ValueError:
        limit = 0

    @property
    def size(self) -> int:
        """Return the size."""
        return self.limit

    @h.query()
    def run(self) -> p.Result[bool]:
        """Run the operation."""
        return r[bool].ok(value=True)


__all__: list[str] = ["StatementService"]
