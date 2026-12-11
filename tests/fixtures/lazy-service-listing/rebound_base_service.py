"""Service whose imported base name is rebound before the class statement.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import h, p, r, s

from .shadow_base import ShadowBase as Base


class ReboundBase(s[bool]):
    """Base the rebound name stands for at run time."""

    @h.query()
    def other(self) -> p.Result[bool]:
        """Run the other operation."""
        return r[bool].ok(value=True)


Base = ReboundBase


class ReboundService(Base):
    """Service whose base name is bound twice in its module."""

    @h.query()
    def own(self) -> p.Result[bool]:
        """Run the own operation."""
        return r[bool].ok(value=True)


__all__: list[str] = ["ReboundBase", "ReboundService"]
