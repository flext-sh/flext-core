"""Service mixing operations with decorated non-operation members.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import flext_core
from flext_core import h, p, s
from pydantic import field_validator


class DecoratedService(s[bool]):
    """Service whose decorated members are not operations."""

    limit: int = 3

    @property
    def size(self) -> int:
        """Return the size."""
        return self.limit

    @classmethod
    def build(cls) -> int:
        """Build nothing."""
        return 1

    @staticmethod
    def helper() -> int:
        """Help."""
        return 1

    @field_validator("limit")
    @classmethod
    def check_limit(cls, value: int) -> int:
        """Validate the limit."""
        return value

    @h.handler()
    def run_job(self) -> p.Result[bool]:
        """Run the job."""
        return flext_core.r[bool].ok(value=True)

    @h.query()
    def read_job(self) -> p.Result[bool]:
        """Read the job."""
        return flext_core.r[bool].ok(value=True)

    @h.query()
    def plain(self) -> p.Result[bool]:
        """Run plainly."""
        return flext_core.r[bool].ok(value=True)


__all__: list[str] = ["DecoratedService"]
