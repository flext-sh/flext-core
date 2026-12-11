"""Service whose base is a function-local class, never decodable.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import h, p, r
from flext_core.service import FlextService


def _local_base() -> type[FlextService[bool]]:
    class LocalBase(FlextService[bool]):
        """Service base declared inside a function."""

    return LocalBase


LocalBase = _local_base()


class LocalBaseService(LocalBase):
    """Service deriving from the function-local base."""

    @h.query()
    def local_op(self) -> p.Result[bool]:
        """Run the local operation."""
        return r[bool].ok(value=True)


__all__: list[str] = ["LocalBaseService"]
