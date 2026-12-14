"""Service whose classmethod hides a base operation.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import flext_core
from flext_core import h, p

from .root_service import RootService


class ClassmethodChild(RootService):
    """Service overriding a base operation with a classmethod."""

    @classmethod
    def root_op(cls) -> p.Result[bool]:
        """Run the operation on the class."""
        return flext_core.r[bool].ok(value=True)

    @h.query()
    def child_op(self) -> p.Result[bool]:
        """Run the child operation."""
        return flext_core.r[bool].ok(value=True)


__all__: list[str] = ["ClassmethodChild"]
