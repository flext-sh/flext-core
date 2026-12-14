"""Service whose property hides a base operation.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from .shadow_base import ShadowBase


class ShadowChild(ShadowBase):
    """Service overriding a base operation with a property."""

    @property
    def status(self) -> str:
        """Return the status text."""
        return "ready"


__all__: list[str] = ["ShadowChild"]
