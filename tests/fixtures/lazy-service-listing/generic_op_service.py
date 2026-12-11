"""Service whose operation is generic.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import h, p, r, s


class GenericOpService(s[bool]):
    """Service with a PEP 695 generic operation."""

    @h.query()
    def echo[T](self) -> p.Result[bool]:
        """Echo generically."""
        return r[bool].ok(value=True)


__all__: list[str] = ["GenericOpService"]
