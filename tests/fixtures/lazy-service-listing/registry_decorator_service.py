"""Service decorated through an attribute of a custom registry object.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Callable

from flext_core import h, p, r, s


class Registry:
    """Registry whose ``handler`` turns a method into a property."""

    @staticmethod
    def handler(func: Callable[[object], int]) -> property:
        """Return ``func`` as a property."""
        return property(func)


reg = Registry()


class RegistryDecoratorService(s[bool]):
    """Service whose ``reg.handler`` member is a property, no operation."""

    @reg.handler
    def size(self) -> int:
        """Return the size."""
        return 1

    @h.query()
    def plain(self) -> p.Result[bool]:
        """Run plainly."""
        return r[bool].ok(value=True)


__all__: list[str] = ["RegistryDecoratorService"]
