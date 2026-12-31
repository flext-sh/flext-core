"""Utilities for relocated helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from examples import e, m


class ExamplesFlextUtilitiesEx07FlextExceptionsHelpers:
    """Utilities for relocated helpers."""

    @staticmethod
    def raise_validation_error() -> None:
        """Raise one ValidationError example for handler exercise.

        Raises:
        ValidationError: Always.

        """
        raise e.ValidationError(
            m.Examples.ErrorMessages.INVALID,
            field="email",
            value="bad",
        )

    @staticmethod
    def raise_rate_limit_error() -> None:
        """Raise one RateLimitError example for handler exercise.

        Raises:
        RateLimitError: Always.

        """
        raise e.RateLimitError(
            m.Examples.ErrorMessages.SLOW_DOWN,
            limit=100,
            window_seconds=60,
            retry_after=1.5,
        )

    @staticmethod
    def raise_operation_error() -> None:
        """Raise one OperationError example for handler exercise.

        Raises:
        OperationError: Always.

        """
        raise e.OperationError(
            m.Examples.ErrorMessages.FAILED_OP,
            operation="publish",
            reason="quota",
        )

    @staticmethod
    def raise_not_found_error() -> None:
        """Raise one NotFoundError example for handler exercise.

        Raises:
        NotFoundError: Always.

        """
        raise e.NotFoundError(
            m.Examples.ErrorMessages.MISSING,
            resource_type="User",
            resource_id="404",
        )

    @staticmethod
    def raise_flext_type_error() -> None:
        """Raise one FlextTypeError example for handler exercise.

        Raises:
        FlextTypeError: Always.

        """
        raise e.FlextTypeError(
            m.Examples.ErrorMessages.WRONG_TYPE,
            expected_type=str,
            actual_type=int,
        )

    @staticmethod
    def raise_flext_timeout_error() -> None:
        """Raise one FlextTimeoutError example for handler exercise.

        Raises:
        FlextTimeoutError: Always.

        """
        raise e.FlextTimeoutError(
            m.Examples.ErrorMessages.LATE,
            timeout_seconds=2.0,
            operation="sync",
        )

    @staticmethod
    def raise_flext_connection_error() -> None:
        """Raise one FlextConnectionError example for handler exercise.

        Raises:
        FlextConnectionError: Always.

        """
        raise e.FlextConnectionError(
            m.Examples.ErrorMessages.DOWN,
            host="127.0.0.1",
            port=5432,
            timeout=3.5,
        )

    @staticmethod
    def raise_conflict_error() -> None:
        """Raise one ConflictError example for handler exercise.

        Raises:
        ConflictError: Always.

        """
        raise e.ConflictError(
            m.Examples.ErrorMessages.CONFLICT,
            resource_type="User",
            resource_id="13",
            conflict_reason="duplicate",
        )

    @staticmethod
    def raise_configuration_error() -> None:
        """Raise one ConfigurationError example for handler exercise.

        Raises:
        ConfigurationError: Always.

        """
        raise e.ConfigurationError(
            m.Examples.ErrorMessages.BAD_CFG,
            config_key="db.host",
            config_source="env",
        )

    @staticmethod
    def raise_circuit_breaker_error() -> None:
        """Raise one CircuitBreakerError example for handler exercise.

        Raises:
        CircuitBreakerError: Always.

        """
        raise e.CircuitBreakerError(
            m.Examples.ErrorMessages.OPEN,
            service_name="billing",
            failure_count=5,
            reset_timeout=30.0,
        )

    @staticmethod
    def raise_authorization_error() -> None:
        """Raise one AuthorizationError example for handler exercise.

        Raises:
        AuthorizationError: Always.

        """
        raise e.AuthorizationError(
            m.Examples.ErrorMessages.NOPE,
            user_id="u-2",
            resource="invoice:7",
            permission="read",
        )

    @staticmethod
    def raise_authentication_error() -> None:
        """Raise one AuthenticationError example for handler exercise.

        Raises:
        AuthenticationError: Always.

        """
        raise e.AuthenticationError(
            m.Examples.ErrorMessages.AUTH_FAIL,
            auth_method="token",
            user_id="u-1",
        )

    @staticmethod
    def raise_attribute_access_error() -> None:
        """Raise one AttributeAccessError example for handler exercise.

        Raises:
        AttributeAccessError: Always.

        """
        raise e.AttributeAccessError(
            m.Examples.ErrorMessages.BAD_ATTR,
            attribute_name="secret",
            attribute_context="UserModel",
        )


__all__: list[str] = ["ExamplesFlextUtilitiesEx07FlextExceptionsHelpers"]
