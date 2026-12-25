"""Behavioral tests for the handler callable factory public contract.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from flext_infra import FlextInfraTestRunner

from tests import c, h, m, r, t, tm, u

if TYPE_CHECKING:
    from tests import p


class TestsFlextCoreHandlersFactory(u.TestsFlextFlextHandlers):
    """Assert observable behavior of ``h.create_from_callable`` and handlers."""

    @staticmethod
    def test_callable_result_is_wrapped_in_success() -> None:
        # Arrange
        """Test callable result is wrapped in success."""

        def simple_handler(message: t.Scalar) -> t.Scalar:
            return (
                f"handled_{message.decode() if isinstance(message, bytes) else message}"
            )

        # Act
        handler = h.create_from_callable(
            simple_handler,
            handler_name="simple_handler",
            handler_type=c.HandlerType.COMMAND,
        )

        # Assert
        tm.that(handler.handler_name, eq="simple_handler")
        u.Tests.assert_success(handler.handle("test"), expected_value="handled_test")

    @staticmethod
    def test_callable_returning_result_is_passed_through() -> None:
        # Arrange
        """Test callable returning result is passed through."""

        def result_handler(message: t.Scalar) -> t.Scalar:
            payload = message.decode() if isinstance(message, bytes) else message
            return (
                r[t.Scalar]
                .ok(
                    f"result_{payload}",
                )
                .value
            )

        # Act
        handler = h.create_from_callable(
            result_handler,
            handler_name="result_handler",
            handler_type=c.HandlerType.QUERY,
        )

        # Assert
        u.Tests.assert_success(handler.handle("test"), expected_value="result_test")

    @staticmethod
    def test_callable_raising_produces_failure_result() -> None:
        # Arrange
        """Test callable raising produces failure result."""

        def failing_handler(message: t.Scalar) -> t.Scalar:
            _ = message
            msg = "Handler failed"
            raise ValueError(msg)

        # Act
        handler = h.create_from_callable(
            failing_handler,
            handler_name="failing_handler",
            handler_type=c.HandlerType.COMMAND,
        )
        result = handler.handle("test")

        # Assert
        u.Tests.assert_failure(result, expected_error="Handler failed")

    @staticmethod
    def test_invalid_mode_raises_validation_error() -> None:
        # Arrange
        """Test invalid mode raises validation error."""

        def invalid_handler(message: t.Scalar) -> t.Scalar:
            return (
                f"invalid_{message.decode() if isinstance(message, bytes) else message}"
            )

        # Act / Assert
        with FlextInfraTestRunner.nodes.raises(c.ValidationError):
            h.create_from_callable(
                invalid_handler,
                handler_name="invalid_handler",
                handler_type=cast("c.HandlerType", "invalid_mode"),
            )

    @staticmethod
    def test_handler_name_defaults_to_callable_name() -> None:
        # Arrange
        """Test handler name defaults to callable name."""

        def named_callable(message: t.Scalar) -> t.Scalar:
            return (
                f"named_{message.decode() if isinstance(message, bytes) else message}"
            )

        # Act
        handler = h.create_from_callable(named_callable)

        # Assert
        tm.that(handler.handler_name, eq="named_callable")

    @staticmethod
    def test_two_handlers_keep_their_own_callable_name_and_mode() -> None:
        """Handlers of different value types share no state."""

        def text(message: t.Scalar) -> t.Scalar:
            return f"text_{message}"

        def length(message: t.Scalar) -> t.Scalar:
            return len(str(message))

        first = h.create_from_callable(text, handler_type=c.HandlerType.COMMAND)
        second = h.create_from_callable(length, handler_type=c.HandlerType.QUERY)

        u.Tests.assert_success(second.handle("four"), expected_value=4)
        u.Tests.assert_success(first.handle("four"), expected_value="text_four")
        tm.that(first.handler_name, eq="text")
        tm.that(second.handler_name, eq="length")
        tm.that(first.mode, eq=c.HandlerType.COMMAND)
        tm.that(second.mode, eq=c.HandlerType.QUERY)
        tm.that(type(first) is type(second), eq=True)

    def test_calling_a_handler_runs_its_handle(self) -> None:
        """A handler instance is itself callable."""
        settings = u.Tests.FlextTestsUtilitiesHandlerHelpers.create_handler_config(
            "test_call", "Test Call"
        )

        result = self.ConcreteTestHandler(settings=settings)("payload")

        u.Tests.assert_success(result, expected_value="processed_payload")

    @staticmethod
    def test_callable_handler_declares_its_message_type() -> None:
        """The dispatcher reads the resolved message type, not its source text."""

        def echo(message: t.Scalar) -> t.Scalar:
            return message

        handler = h.create_from_callable(echo)

        tm.that(tuple(u.compute_accepted_message_types(type(handler))), eq=("Scalar",))

    @staticmethod
    def test_handler_config_overrides_name_and_type() -> None:
        # Arrange
        """Test handler config overrides name and type."""

        def any_callable(message: t.Scalar) -> t.Scalar:
            return f"any_{message.decode() if isinstance(message, bytes) else message}"

        config = u.Tests.FlextTestsUtilitiesHandlerHelpers.create_handler_config(
            "cfg_id",
            "ConfiguredName",
            m.Tests.HandlerConfigParams(
                handler_type=c.HandlerType.EVENT,
                handler_mode=c.HandlerType.EVENT,
            ),
        )

        # Act
        handler = h.create_from_callable(any_callable, handler_config=config)

        # Assert
        tm.that(handler.handler_name, eq="ConfiguredName")
        tm.that(handler.mode, eq=c.HandlerType.EVENT)

    @staticmethod
    @FlextInfraTestRunner.nodes.mark.parametrize(
        "scenario",
        u.TestsFlextFlextHandlers.HANDLER_TYPES,
    )
    def test_mode_reflects_requested_handler_type(
        scenario: u.TestsFlextFlextHandlers.HandlerTypeScenario,
    ) -> None:
        # Arrange
        """Test mode reflects requested handler type."""

        def any_callable(message: t.Scalar) -> t.Scalar:
            return f"any_{message.decode() if isinstance(message, bytes) else message}"

        # Act
        by_type = h.create_from_callable(
            any_callable,
            handler_type=scenario.handler_type,
        )

        # Assert
        tm.that(by_type.mode, eq=scenario.handler_mode)

    def test_execute_returns_processed_success(self) -> None:
        # Arrange
        """Test execute returns processed success."""
        settings = u.Tests.FlextTestsUtilitiesHandlerHelpers.create_handler_config(
            "test_execute", "Test Execute"
        )
        handler = self.ConcreteTestHandler(settings=settings)

        # Act
        result = handler.execute("test_message")

        # Assert
        u.Tests.assert_success(result, expected_value="processed_test_message")

    def test_execute_propagates_validation_failure(self) -> None:
        # Arrange
        """Test execute propagates validation failure."""
        settings = u.Tests.FlextTestsUtilitiesHandlerHelpers.create_handler_config(
            "test_execute", "Test Execute"
        )
        handler = self.ConcreteTestHandler(settings=settings)

        # Act
        result = handler.execute(None)

        # Assert
        u.Tests.assert_failure(result, expected_error=c.ERR_MESSAGE_CANNOT_BE_NONE)

    def test_handle_rejects_non_string_message(self) -> None:
        # Arrange
        """Test handle rejects non string message."""
        settings = u.Tests.FlextTestsUtilitiesHandlerHelpers.create_handler_config(
            "test_reject", "Test Reject"
        )
        handler = self.ConcreteTestHandler(settings=settings)

        # Act
        result = handler.handle(42)

        # Assert
        u.Tests.assert_failure(result, expected_error=c.Tests.UNEXPECTED_MESSAGE_TYPE)

    @staticmethod
    def _dispatch_settings() -> p.HandlerConfig:
        """Build the command-dispatch handler configuration for dispatch tests.

        Returns:
            The configured ``m.HandlerConfig`` settings.

        """
        return u.Tests.FlextTestsUtilitiesHandlerHelpers.create_handler_config(
            "test_dispatch",
            "Test Dispatch",
            m.Tests.HandlerConfigParams(
                handler_type=c.HandlerType.COMMAND,
                handler_mode=c.HandlerType.COMMAND,
            ),
        )

    def test_dispatch_message_runs_pipeline_to_success(self) -> None:
        # Arrange
        """Test dispatch message runs pipeline to success."""
        handler = self.ConcreteTestHandler(settings=self._dispatch_settings())

        # Act
        result = handler.dispatch_message("payload")

        # Assert
        u.Tests.assert_success(result, expected_value="processed_payload")

    def test_dispatch_message_rejects_incompatible_operation(self) -> None:
        # Arrange
        """Test dispatch message rejects incompatible operation."""
        handler = self.ConcreteTestHandler(settings=self._dispatch_settings())

        # Act
        result = handler.dispatch_message("payload", operation=c.HandlerMode.QUERY)

        # Assert
        tm.that(result.failure, truth=True)
        tm.that(result.error, none=False)

    def test_can_handle_message_type(self) -> None:
        # Arrange
        """Test can handle message type."""
        settings = u.Tests.FlextTestsUtilitiesHandlerHelpers.create_handler_config(
            "test_can_handle", "Test Can Handle"
        )
        handler = self.ConcreteTestHandler(settings=settings)

        # Act / Assert
        tm.that(handler.can_handle(str) is True, truth=True)

    def test_mode_reflects_configured_handler_type(self) -> None:
        # Arrange
        """Test mode reflects configured handler type."""
        settings = u.Tests.FlextTestsUtilitiesHandlerHelpers.create_handler_config(
            "test_mode_property",
            "Test Mode Property",
            m.Tests.HandlerConfigParams(
                handler_type=c.HandlerType.COMMAND,
                handler_mode=c.HandlerType.COMMAND,
            ),
        )
        handler = self.ConcreteTestHandler(settings=settings)

        # Act / Assert
        tm.that(handler.mode, eq=c.HandlerType.COMMAND)

    @FlextInfraTestRunner.nodes.mark.parametrize(
        ("payload", "expected_success"),
        [("non_empty", True), ("", False)],
    )
    def test_validate_message_reports_payload_validity(
        self,
        payload: str,
        *,
        expected_success: bool,
    ) -> None:
        # Arrange
        """Test validate message reports payload validity."""
        settings = u.Tests.FlextTestsUtilitiesHandlerHelpers.create_handler_config(
            "test_validate", "Test Validate"
        )
        handler = self.ValidationTestHandler(settings=settings)

        # Act
        result = handler.validate_message(payload)

        # Assert
        tm.that(result.success is expected_success, truth=True)

    def test_failing_handler_returns_descriptive_failure(self) -> None:
        # Arrange
        """Test failing handler returns descriptive failure."""
        settings = u.Tests.FlextTestsUtilitiesHandlerHelpers.create_handler_config(
            "test_failing", "Test Failing"
        )
        handler = self.FailingTestHandler(settings=settings)

        # Act
        result = handler.handle("payload")

        # Assert
        u.Tests.assert_failure(result, expected_error="Handler failed for: payload")
