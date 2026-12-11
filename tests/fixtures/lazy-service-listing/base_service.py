"""Base service whose operation a derived fixture service inherits.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import h, p, r
from flext_core.service import FlextService


class BaseListingService(FlextService):
    """Service base declaring one inherited operation."""

    @h.query()
    def inherited(self) -> p.Result[bool]:
        """Report the inherited operation.

        Returns:
            The resulting ``p.Result[bool]``.

        """
        return r[bool].ok(value=True)


__all__: list[str] = ["BaseListingService"]
