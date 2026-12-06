"""PEP 695 service bases with local and captured type parameters.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import p, r, s


class GenericService[T](s[T]):
    """Service whose single type parameter is a fast local."""

    def ping(self) -> p.Result[bool]:
        """Answer the generic ping."""
        return r[bool].ok(value=True)


class GenericPairService[T, U](s[tuple[T, U]]):
    """Service whose two type parameters use a combined local load."""

    def ping(self) -> p.Result[bool]:
        """Answer the pair ping."""
        return r[bool].ok(value=True)


class CapturedGenericService[T](s[T]):
    """Service whose method captures its type parameter."""

    def ping(self) -> p.Result[bool]:
        """Answer the captured generic ping."""
        return r[bool].ok(value=bool(T))


class Container:
    """Keep a generic service in a class namespace."""

    class Service[T](s[T]):
        """Resolve its base through the enclosing class dictionary."""

        def ping(self) -> p.Result[bool]:
            """Answer the nested generic ping."""
            return r[bool].ok(value=True)
