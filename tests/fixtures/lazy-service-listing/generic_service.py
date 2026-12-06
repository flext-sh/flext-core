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


class OtherBase[T]:
    """A generic base outside the service hierarchy."""


class ShadowedContainer:
    """A local alias takes precedence over the global service facade."""

    s = OtherBase

    class Service[T](s[T]):
        """Use the class-local base instead of the global service facade."""

        def ping(self) -> p.Result[bool]:
            """Answer the shadowed generic ping."""
            return r[bool].ok(value=True)


class DeletedShadowContainer:
    """A later deletion does not change an already evaluated class base."""

    s = OtherBase

    class Service[T](s[T]):
        """Keep the local base chosen before the alias is deleted."""

        def ping(self) -> p.Result[bool]:
            """Answer the deleted-shadow generic ping."""
            return r[bool].ok(value=True)

    del s


class DeletedBeforeContainer:
    """An alias deleted before declaration leaves the global facade visible."""

    s = OtherBase
    del s

    class Service[T](s[T]):
        """Use the global service facade after the local alias is deleted."""

        def ping(self) -> p.Result[bool]:
            """Answer the deleted-before generic ping."""
            return r[bool].ok(value=True)


class LateShadowContainer:
    """A later alias cannot change the base already chosen by the service."""

    class Service[T](s[T]):
        """Use the global service facade before the local alias is assigned."""

        def ping(self) -> p.Result[bool]:
            """Answer the late-shadow generic ping."""
            return r[bool].ok(value=True)

    s = OtherBase


class ConditionalShadowContainer:
    """A conditional deletion cannot establish an unconditional global lookup."""

    FLAG = False
    s = OtherBase
    if FLAG:
        del s

    class Service[T](s[T]):
        """Keep the local base when the deletion branch is not taken."""

        def ping(self) -> p.Result[bool]:
            """Answer the conditional-shadow generic ping."""
            return r[bool].ok(value=True)


class LoopShadowContainer:
    """A backedge can change the base before the final nested declaration."""

    iteration = 0
    while True:

        class Service[T](s[T]):
            """Use the base visible in the current iteration."""

            def ping(self) -> p.Result[bool]:
                """Answer the loop-shadow generic ping."""
                return r[bool].ok(value=True)

        s = OtherBase
        iteration += 1
        if iteration == 2:
            break
