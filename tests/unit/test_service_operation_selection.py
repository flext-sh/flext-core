"""Behavioral tests for what a transport publishes and the scope it asks for.

ADR-041 Decision 2 selects operations by name; Decision 3 gives a silent
declaration the scope of its kind.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_infra import FlextInfraTestRunner

from tests import h, m, p, r, s, tm, u


class TestsFlextServiceOperationSelection:
    """Public contract of ``names`` and of the derived scope."""

    class Ledger(s[bool]):
        """Service with one silent operation of each kind and explicit scopes."""

        ready: bool = True

        @h.handler()
        def post(self) -> p.Result[bool]:
            """Post the entries.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(self.ready)

        @h.handler(options=m.DecoratorConfig(scope="read", priority=1))
        def preview(self) -> p.Result[bool]:
            """Preview the entries.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(self.ready)

        @h.query(options=m.DecoratorConfig(scope="admin"))
        def secrets(self) -> p.Result[bool]:
            """Report the protected state.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(self.ready)

        @h.query(options=m.DecoratorConfig(priority=1))
        def status(self) -> p.Result[bool]:
            """Report the state.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(self.ready)

    def test_names_select_from_the_same_catalogue(self) -> None:
        """Only the named operations are returned, in catalogue order."""
        post, _, _, status = u.service_operations(self.Ledger)

        tm.that(u.service_operations(self.Ledger, names=("status",)), eq=(status,))
        tm.that(
            u.service_operations(self.Ledger, names=("status", "post")),
            eq=(post, status),
        )

    def test_unknown_name_fails(self) -> None:
        """A name the service does not declare is never ignored."""
        with FlextInfraTestRunner.nodes.raises(TypeError, match="absent"):
            u.service_operations(self.Ledger, names=("status", "absent"))

    def test_scope_comes_from_the_declaration_or_the_kind(self) -> None:
        """An explicit scope wins; silence means write for a command, else read."""
        tm.that(
            {op.name: op.scope for op in u.service_operations(self.Ledger)},
            eq={
                "post": "write",
                "preview": "read",
                "secrets": "admin",
                "status": "read",
            },
        )


__all__: list[str] = ["TestsFlextServiceOperationSelection"]
