"""Services writing their namespace dynamically.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import inspect
from typing import ClassVar

from flext_core import h, p, r, s


class LocalsService(s[bool]):
    """Service binding an alias through ``locals()``."""

    @h.query()
    def run(self) -> p.Result[bool]:
        """Run the operation."""
        return r[bool].ok(value=True)

    locals()["dyn"] = run


class FrameService(s[bool]):
    """Service binding an alias through its frame's namespace."""

    @h.query()
    def run(self) -> p.Result[bool]:
        """Run the operation."""
        return r[bool].ok(value=True)

    inspect.currentframe().f_locals["dyn"] = run


class AttributeService(s[bool]):
    """Service storing an attribute of its operation."""

    @h.query()
    def run(self) -> p.Result[bool]:
        """Run the operation."""
        return r[bool].ok(value=True)

    run.marker = True


class DelAttrService(s[bool]):
    """Service deleting an attribute of its operation."""

    @h.query()
    def run(self) -> p.Result[bool]:
        """Run the operation."""
        return r[bool].ok(value=True)

    del run.__kwdefaults__


class SetattrService(s[bool]):
    """Service writing its operation through ``setattr``."""

    @h.query()
    def run(self) -> p.Result[bool]:
        """Run the operation."""
        return r[bool].ok(value=True)

    setattr(run, "marker", True)  # noqa: B010


class DefaultCallService(s[bool]):
    """Service calling a function for a field value."""

    size: ClassVar[int] = int("1")

    @h.query()
    def run(self) -> p.Result[bool]:
        """Run the operation."""
        return r[bool].ok(value=self.size > 0)


__all__: list[str] = [
    "AttributeService",
    "DefaultCallService",
    "DelAttrService",
    "FrameService",
    "LocalsService",
    "SetattrService",
]
