"""Behavioral tests for the handler dispatch pipeline public contract.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import override

import flext_infra

from tests import c, h, m, p, r, t, tm, u


class TestsFlextHandlersDispatch(u.TestsFlextFlextHandlers):
    """Assert observable dispatch/execute behavior, not implementation details."""

    @staticmethod
    def _command_settings(handler_id: str) -> p.HandlerConfig:
        return u.Tests.FlextTestsUtilitiesHandlerHelpers.create_handler_config(
            handler_id,
            handler_id.replace("_", " ").title(),
            m.Tests.HandlerConfigParams(
                handler_type=c.HandlerType.COMMAND,
                handler_mode=c.HandlerType.COMMAND,
            ),
        )

    def test_execute_returns_processed_payload_for_dict_message(self) -> None:
        """Test execute returns processed payload for dict message."""

        class DictHandler(h[t.JsonMapping, t.JsonPayload]):
            def __init__(self, *, settings: p.HandlerConfig | None = None) -> None:
                """Initialize the dict-message handler with optional settings."""
                super().__init__(settings=settings)

            @override
            def execute(self, message: t.JsonMapping) -> p.Result[t.JsonPayload]:
                return self.handle(message)

            @override
            def handle(
                self,
                message: Mapping[str, t.JsonValue],
            ) -> p.Result[t.JsonPayload]:
                if not isinstance(message, dict):
                    return r[t.JsonPayload].fail(c.Tests.UNEXPECTED_MESSAGE_TYPE)
                return r[t.JsonPayload].ok(f"processed_{message}")

        handler = DictHandler(settings=self._command_settings("dict_command"))
        dict_message = {"command_id": "cmd_123", "data": "test_data"}

        result = handler.execute(dict_message)

        _ = u.Tests.assert_success(result, expected_value=f"processed_{dict_message}")

    def test_execute_returns_processed_payload_for_string_message(self) -> None:
        """Test execute returns processed payload for string message."""
        handler = self.ConcreteTestHandler(
            settings=self._command_settings("string_command"),
        )

        result = handler.execute("hello")

        _ = u.Tests.assert_success(result, expected_value="processed_hello")

    def test_execute_rejects_none_message_via_validation(self) -> None:
        """Test execute rejects none message via validation."""
        handler = self.ConcreteTestHandler(
            settings=self._command_settings("none_command"),
        )

        result = handler.execute(None)

        _ = u.Tests.assert_failure(result, expected_error=c.ERR_MESSAGE_CANNOT_BE_NONE)

    def test_dispatch_matching_operation_returns_processed_payload(self) -> None:
        """Test dispatch matching operation returns processed payload."""
        handler = self.ConcreteTestHandler(
            settings=self._command_settings("dispatch_ok"),
        )

        result = handler.dispatch_message(
            "test_message", operation=c.HandlerMode.COMMAND
        )

        _ = u.Tests.assert_success(result, expected_value="processed_test_message")

    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        (c.ContextScope.OPERATION, "expected_error"),
        [
            (
                c.HandlerMode.QUERY,
                "Handler with mode 'command' cannot execute query pipelines",
            ),
            (
                c.HandlerType.EVENT,
                "Handler with mode 'command' cannot execute event pipelines",
            ),
        ],
    )
    def test_dispatch_incompatible_operation_fails(
        self,
        operation: str,
        expected_error: str,
    ) -> None:
        """Test dispatch incompatible operation fails."""
        handler = self.ConcreteTestHandler(
            settings=self._command_settings("dispatch_mode_error"),
        )

        result = handler.dispatch_message("test_message", operation=operation)

        _ = u.Tests.assert_failure(result, expected_error=expected_error)

    def test_dispatch_rejects_unhandleable_message_type(self) -> None:
        """Test dispatch rejects unhandleable message type."""

        class RestrictiveHandler(
            u.TestsFlextFlextHandlers.ConcreteTestHandler,
        ):
            def __init__(self, *, settings: p.HandlerConfig | None = None) -> None:
                """Initialize the restrictive handler with optional settings."""
                super().__init__(settings=settings)

            @override
            def can_handle(self, message_type: type) -> bool:
                _ = message_type
                return False

        handler = RestrictiveHandler(
            settings=self._command_settings("dispatch_cannot_handle"),
        )

        result = handler.dispatch_message(
            "test_message", operation=c.HandlerMode.COMMAND
        )

        _ = u.Tests.assert_failure(
            result,
            expected_error="Handler cannot handle message type str",
        )

    def test_dispatch_propagates_validation_failure(self) -> None:
        """Test dispatch propagates validation failure."""

        class ValidationFailingHandler(
            u.TestsFlextFlextHandlers.ConcreteTestHandler,
        ):
            def __init__(self, *, settings: p.HandlerConfig | None = None) -> None:
                """Initialize the validation-failing handler with optional settings."""
                super().__init__(settings=settings)

            @staticmethod
            @override
            def validate_message(data: t.JsonPayload) -> p.Result[bool]:
                _ = data
                return r[bool].fail(c.Tests.VALIDATION_FAILED_FOR_TEST)

        handler = ValidationFailingHandler(
            settings=self._command_settings("dispatch_validation_failure"),
        )

        result = handler.dispatch_message(
            "test_message", operation=c.HandlerMode.COMMAND
        )

        _ = u.Tests.assert_failure(
            result,
            expected_error="Message validation failed: Validation failed for test",
        )

    def test_dispatch_converts_handler_exception_to_critical_failure(self) -> None:
        """Test dispatch converts handler exception to critical failure."""

        class ExceptionHandler(
            u.TestsFlextFlextHandlers.ConcreteTestHandler,
        ):
            def __init__(self, *, settings: p.HandlerConfig | None = None) -> None:
                """Initialize the exception-raising handler with optional settings."""
                super().__init__(settings=settings)

            @override
            def handle(self, message: t.JsonPayload) -> p.Result[t.JsonPayload]:
                _ = message
                msg = "Test exception in handler"
                raise ValueError(msg)

        handler = ExceptionHandler(
            settings=self._command_settings("dispatch_exception"),
        )

        result = handler.dispatch_message(
            "test_message", operation=c.HandlerMode.COMMAND
        )

        _ = u.Tests.assert_failure(
            result,
            expected_error="Critical handler failure: Test exception in handler",
        )

    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "message_type", [str, int, dict]
    )
    def test_flexible_handler_accepts_any_message_type(
        self,
        message_type: type,
    ) -> None:
        """Test flexible handler accepts any message type."""
        handler = self.ConcreteTestHandler(
            settings=self._command_settings("can_handle"),
        )

        tm.that(handler.can_handle(message_type) is True, truth=True)

    def test_validate_message_reports_success_and_failure(self) -> None:
        """Test validate message reports success and failure."""
        handler = self.ConcreteTestHandler(
            settings=self._command_settings("validate_message"),
        )

        _ = u.Tests.assert_success(
            handler.validate_message("test_message"),
            expected_value=True,
        )
        _ = u.Tests.assert_failure(
            handler.validate_message(None),
            expected_error=c.ERR_MESSAGE_CANNOT_BE_NONE,
        )
