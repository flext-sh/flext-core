"""Service that declares no operation.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import s


class EmptyService(s[bool]):
    """Service with a property and no operation."""

    @property
    def size(self) -> int:
        """Return the size."""
        return 1


__all__: list[str] = ["EmptyService"]
