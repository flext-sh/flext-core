"""Service whose body holds an inlined comprehension and no conditional binding.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import ClassVar

import flext_core
from flext_core import h, p, s


class ComprehensionService(s[bool]):
    """Service whose comprehension jumps around no member binding."""

    squares: ClassVar[list[int]] = [n * n for n in (0, 1, 2)]

    @h.query()
    def run(self) -> p.Result[bool]:
        """Run the operation."""
        return flext_core.r[bool].ok(value=sum(self.squares) > 0)


__all__: list[str] = ["ComprehensionService"]
