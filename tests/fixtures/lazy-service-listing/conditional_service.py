"""Services whose members are bound only on some execution paths.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_core import h, p, r, s

FLAG = False
MODE = "plain"


class FlagService(s[bool]):
    """Service defining an operation under a false module flag."""

    if FLAG:

        def maybe(self) -> p.Result[bool]:
            """Run only when flagged."""
            return r[bool].ok(value=True)

    @h.query()
    def run(self) -> p.Result[bool]:
        """Run the operation."""
        return r[bool].ok(value=True)


class TypeCheckingService(s[bool]):
    """Service defining an operation for type checkers only."""

    if TYPE_CHECKING:

        def typed(self) -> p.Result[bool]:
            """Exist for type checkers only."""
            return r[bool].ok(value=True)

    @h.query()
    def run(self) -> p.Result[bool]:
        """Run the operation."""
        return r[bool].ok(value=True)


class MatchService(s[bool]):
    """Service defining an operation in a ``match`` branch."""

    match MODE:
        case "plain":

            def matched(self) -> p.Result[bool]:
                """Run when the mode matched."""
                return r[bool].ok(value=True)

        case _:
            pass

    @h.query()
    def run(self) -> p.Result[bool]:
        """Run the operation."""
        return r[bool].ok(value=True)


class ChoiceService(s[bool]):
    """Service choosing between a property and an operation."""

    if FLAG:

        @property
        def chosen(self) -> bool:
            """Return the flag."""
            return FLAG

    else:

        @h.query()
        def chosen(self) -> p.Result[bool]:
            """Run the chosen operation."""
            return r[bool].ok(value=True)


__all__: list[str] = [
    "ChoiceService",
    "FlagService",
    "MatchService",
    "TypeCheckingService",
]
