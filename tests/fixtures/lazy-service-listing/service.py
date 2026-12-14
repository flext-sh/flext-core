"""Service listed from bytecode by the discovery tests.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import override

import flext_core
from flext_core import h, p

from .base_service import BaseListingService


class ListingService(BaseListingService):
    """Service with public, private and non-function members."""

    limit: int = 3

    @override
    def execute(self) -> p.Result[bool]:
        """Execute belongs to the kernel, never an operation.

        Returns:
            The resulting ``p.Result[bool]``.

        """
        return flext_core.r[bool].ok(value=True)

    @h.query()
    def status(self) -> p.Result[bool]:
        """Report readiness.

        More detail that the summary leaves out.

        Returns:
            The resulting ``p.Result[bool]``.

        """
        return flext_core.r[bool].ok(value=True)

    @h.query()
    def fetch_items(self) -> p.Result[bool]:
        """Fetch the items."""
        return flext_core.r[bool].ok(value=True)

    def _hidden(self) -> p.Result[bool]:
        """Private, never an operation."""
        return flext_core.r[bool].ok(value=True)


__all__: list[str] = ["ListingService"]
