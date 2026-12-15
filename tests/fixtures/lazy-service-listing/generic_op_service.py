"""Service whose operation is generic.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import flext_core
from flext_core import h, p, s


class GenericOpService(s[bool]):
    """Service with a PEP 695 generic operation."""

    @h.query()
    def echo[T](self) -> p.Result[bool]:
        """Echo generically."""
        return flext_core.r[bool].ok(value=True)


__all__: list[str] = ["GenericOpService"]
