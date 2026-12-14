"""Base service whose operation a derived fixture service inherits.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import flext_core
from flext_core import h, p
from flext_core import FlextService


class BaseListingService(FlextService):
    """Service base declaring one inherited operation."""

    @h.query()
    def inherited(self) -> p.Result[bool]:
        """Report the inherited operation.

        Returns:
            The resulting ``p.Result[bool]``.

        """
        return flext_core.r[bool].ok(value=True)


__all__: list[str] = ["BaseListingService"]
