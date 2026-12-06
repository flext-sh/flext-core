"""Computed generic bases must remain undecodable without executing them.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import p, r, s


def result_type() -> type[bool]:
    """Reject any attempt to execute the base expression."""
    msg = "service listing executed a computed base"
    raise AssertionError(msg)


class TypeFactory:
    """Expose a computed type through an attribute call."""

    @staticmethod
    def result_type() -> type[bool]:
        """Reject any attempt to execute the base expression."""
        return result_type()


class ComputedService[T](s[result_type()]):
    """Service whose subscript calls a global function."""

    def ping(self) -> p.Result[bool]:
        """Answer the computed ping."""
        return r[bool].ok(value=True)


class ComputedAttributeService[T](s[TypeFactory.result_type()]):
    """Service whose subscript calls a dotted function."""

    def ping(self) -> p.Result[bool]:
        """Answer the computed attribute ping."""
        return r[bool].ok(value=True)

