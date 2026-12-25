"""Behavioral tests for the one transport entry point (ADR-019 Decision 5).

Asserts what ``u.invoke_operation`` promises to every transport: input is parsed
once, rejected input reaches no adapter, and the operation's own result or
exception leaves unchanged.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import flext_infra

from tests import c, h, m, p, r, s, tm, u


class TestsFlextCoreInvokeOperation:
    """Public contract of ``u.invoke_operation``."""

    class CommandService(s[bool]):
        """Service with one request operation and one input-less operation."""

        ready: bool = True
        response_prefix: str = "ran "

        @h.handler(command=m.Tests.DispatchRequest)
        def dispatch(self, request: p.Tests.DispatchRequest) -> p.Result[str]:
            """Dispatch one command by name.

            Returns:
                The resulting ``p.Result[str]``.

            """
            return r[str].ok(self.response_prefix + request.command_name)

        @h.query()
        def status(self) -> p.Result[bool]:
            """Report readiness.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            return r[bool].ok(self.ready)

    class ApprovalService(s[bool]):
        """Service whose request model is strict."""

        delay: int = 1

        @h.query(m.Tests.ConfigSection)
        def approval(self, request: p.Tests.ConfigSection) -> p.Result[int]:
            """Tell the year in which one approval takes effect.

            Returns:
                The resulting ``p.Result[int]``.

            """
            return r[int].ok(request.approved.year + self.delay)

    @staticmethod
    def _unavailable() -> p.Service[bool]:
        """Stand for a composition root whose adapters are not configured.

        Raises:
            RuntimeError: Always, so a test proves the service was not built.

        """
        msg = "service built"
        raise RuntimeError(msg)

    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize("built", [True, False])
    def test_invocation_accepts_a_mapping_or_the_built_request(
        self, *, built: bool
    ) -> None:
        """A raw mapping and an already built request reach the same operation."""
        dispatch, _ = u.service_operations(self.CommandService)
        fields = {"command_name": "sync", "tenant": "acme", "environment": "dev"}
        payload = m.Tests.DispatchRequest.model_validate(fields) if built else fields

        result = u.invoke_operation(dispatch, self.CommandService, payload)

        tm.that(tm.ok(result), eq="ran sync")

    def test_strict_request_accepts_the_text_a_transport_carries(self) -> None:
        """A strict date field arrives as text and is still parsed once."""
        (approval,) = u.service_operations(self.ApprovalService)

        result = u.invoke_operation(
            approval, self.ApprovalService, {"approved": "2026-12-24"}
        )

        tm.that(tm.ok(result), eq=2027)

    def test_rejected_input_never_builds_the_service(self) -> None:
        """Invalid input fails with its code and locations before composition."""
        dispatch, _ = u.service_operations(self.CommandService)

        result = u.invoke_operation(
            dispatch, self._unavailable, {"command_name": "sync", "tenant": "acme"}
        )

        tm.fail(result)
        tm.that(result.error_code, eq=c.ErrorCode.VALIDATION_ERROR)
        tm.that(result.error, has="environment")
        tm.that(result.exception, is_=c.ValidationError)

    def test_input_less_operation_runs_and_rejects_any_field(self) -> None:
        """An empty payload runs the operation; an unknown field is refused."""
        _, status = u.service_operations(self.CommandService)

        tm.ok(u.invoke_operation(status, self.CommandService, {}))
        rejected = u.invoke_operation(status, self._unavailable, {"force": True})

        tm.fail(rejected)
        tm.that(rejected.error, has="force")

    def test_operation_exception_escapes_unchanged(self) -> None:
        """Invocation never converts an exception into a failure."""
        _, status = u.service_operations(self.CommandService)

        with flext_infra.FlextInfraTestRunner.nodes.raises(
            RuntimeError, match="service built"
        ):
            u.invoke_operation(status, self._unavailable, {})
