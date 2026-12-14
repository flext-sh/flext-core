"""Services binding members by annotated assignments of bare names.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import flext_core
from flext_core import h, p, s

if TYPE_CHECKING:
    from collections.abc import Callable

DEFAULT = 3


def _shared(self: object) -> p.Result[bool]:
    """Run the shared operation."""
    del self
    return flext_core.r[bool].ok(value=True)


class ClassVarAliasService(s[bool]):
    """Service whose ``ClassVar`` names an operation of the same body."""

    @h.query()
    def run(self) -> p.Result[bool]:
        """Run the operation."""
        return flext_core.r[bool].ok(value=True)

    again: ClassVar[Callable[..., p.Result[bool]]] = run


class ClassVarModuleService(s[bool]):
    """Service whose ``ClassVar`` names a module-level function."""

    shared: ClassVar[Callable[..., p.Result[bool]]] = _shared

    @h.query()
    def plain(self) -> p.Result[bool]:
        """Run plainly."""
        return flext_core.r[bool].ok(value=True)


class FieldDefaultService(s[bool]):
    """Service whose field defaults to a module-level constant."""

    limit: int = DEFAULT

    @h.query()
    def plain(self) -> p.Result[bool]:
        """Run plainly."""
        return flext_core.r[bool].ok(value=True)


__all__: list[str] = [
    "ClassVarAliasService",
    "ClassVarModuleService",
    "FieldDefaultService",
]
