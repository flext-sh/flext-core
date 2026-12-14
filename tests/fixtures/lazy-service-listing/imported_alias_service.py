"""Service decorated through ``property`` aliased in another module.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import flext_core
from flext_core import h, p, s

from .alias_service import prop


class ImportedAliasService(s[bool]):
    """Service whose property decorator is imported under an alias."""

    @prop
    def size(self) -> int:
        """Return the size."""
        return 1

    @h.query()
    def plain(self) -> p.Result[bool]:
        """Run plainly."""
        return flext_core.r[bool].ok(value=True)


__all__: list[str] = ["ImportedAliasService"]
