"""Service overriding a base operation with ``@override``.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import override

import flext_core
from flext_core import h, p

from .root_service import RootService


class OverrideService(RootService):
    """Service whose overriding operation stays an operation."""

    @override
    @h.query()
    def root_op(self) -> p.Result[bool]:
        """Run the overriding operation."""
        return flext_core.r[bool].ok(value=False)


__all__: list[str] = ["OverrideService"]
