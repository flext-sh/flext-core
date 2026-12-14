"""Service whose base is a same-module alias of the facade.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import flext_core
from flext_core import h, p, s

Base = s


class AliasBaseService(Base[bool]):
    """Service subscripting a module alias of the service facade."""

    @h.query()
    def based(self) -> p.Result[bool]:
        """Run on the aliased base."""
        return flext_core.r[bool].ok(value=True)


__all__: list[str] = ["AliasBaseService"]
