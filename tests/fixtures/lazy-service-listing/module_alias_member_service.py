"""Service binding a module-level function as a member.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import h, p, r, s


def _shared(self: object) -> p.Result[bool]:
    """Run the shared operation."""
    del self
    return r[bool].ok(value=True)


class ModuleAliasMemberService(s[bool]):
    """Service whose member is a module-level function."""

    shared = _shared

    @h.query()
    def plain(self) -> p.Result[bool]:
        """Run plainly."""
        return r[bool].ok(value=True)


__all__: list[str] = ["ModuleAliasMemberService"]
