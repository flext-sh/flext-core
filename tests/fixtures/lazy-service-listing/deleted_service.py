"""Services whose body deletes a member it bound.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import h, p, r, s


class GoneService(s[bool]):
    """Service deleting an operation it defined."""

    @h.query()
    def gone(self) -> p.Result[bool]:
        """Be deleted."""
        return r[bool].ok(value=True)

    del gone

    @h.query()
    def run(self) -> p.Result[bool]:
        """Run the operation."""
        return r[bool].ok(value=True)


class AliasDelService(s[bool]):
    """Service keeping an alias of an operation it deletes."""

    @h.query()
    def run(self) -> p.Result[bool]:
        """Run the operation."""
        return r[bool].ok(value=True)

    alias = run
    del run


class SizeBase(s[bool]):
    """Base declaring the ``size`` operation."""

    @h.query()
    def size(self) -> p.Result[bool]:
        """Report the size."""
        return r[bool].ok(value=True)


class PropertyDelService(SizeBase):
    """Service deleting a property that shadowed a base operation."""

    @property
    def size(self) -> bool:
        """Return the size flag."""
        return True

    del size


__all__: list[str] = [
    "AliasDelService",
    "GoneService",
    "PropertyDelService",
    "SizeBase",
]
