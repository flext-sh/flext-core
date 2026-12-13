"""Service whose operation has no docstring.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import h, p, r, s


class UndocumentedService(s[bool]):
    """Service with an undocumented operation."""

    @h.query()
    def status(self) -> p.Result[bool]:
        return r[bool].ok(value=True)


__all__: list[str] = ["UndocumentedService"]
