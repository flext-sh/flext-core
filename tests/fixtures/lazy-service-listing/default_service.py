"""Service whose operation default names an excluded decorator.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import h, p, r, s


class DefaultService(s[bool]):
    """Service whose default value is not a decorator."""

    @h.query()
    def run(self, value: object = property) -> p.Result[bool]:
        """Run with a default naming an excluded decorator."""
        return r[bool].ok(value=bool(value))


__all__: list[str] = ["DefaultService"]
