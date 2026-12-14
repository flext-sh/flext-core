"""Service whose base is the decoded service root.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import flext_core
from flext_core import h, p
from flext_core import FlextService


class RootService(FlextService[bool]):
    """Service deriving straight from the decoded service root."""

    @h.query()
    def root_op(self) -> p.Result[bool]:
        """Run the root operation."""
        return flext_core.r[bool].ok(value=True)


__all__: list[str] = ["RootService"]
