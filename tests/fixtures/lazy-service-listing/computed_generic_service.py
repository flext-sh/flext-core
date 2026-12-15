"""Computed generic bases must remain undecodable without executing them.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import flext_core
from flext_core import s
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flext_core import p



class TypeFactory:
    """Expose a computed type through a global class call."""

    def __new__(cls) -> type[bool]:
        """Reject any attempt to execute the base expression."""
        msg = "service listing executed a computed base"
        raise AssertionError(msg)


class FactoryNamespace:
    """Expose a computed type through a nested class call."""

    class Index:
        """Keep the dotted class name statically resolvable."""

        def __new__(cls) -> type[bool]:
            """Reject any attempt to execute the base expression."""
            msg = "service listing executed a computed attribute base"
            raise AssertionError(msg)


class ComputedService[T](s[TypeFactory()]):
    """Service whose subscript calls a global class."""

    def ping(self) -> p.Result[bool]:
        """Answer the computed ping."""
        return flext_core.r[bool].ok(value=True)


class ComputedAttributeService[T](s[FactoryNamespace.Index()]):
    """Service whose subscript calls a dotted class."""

    def ping(self) -> p.Result[bool]:
        """Answer the computed attribute ping."""
        return flext_core.r[bool].ok(value=True)
