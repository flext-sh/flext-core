"""Exception example sections kept below the module LOC cap.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from examples import ExamplesFlextShared, e, p
from examples._utilities.ex_07_flext_exceptions_helpers import (
    ExamplesFlextUtilitiesEx07FlextExceptionsHelpers,
)


class ExamplesFlextExceptionSubclasses(ExamplesFlextShared):
    """Exercise structured exception subclasses."""

    def _exercise_specific_exceptions(self) -> None:
        self.section("subclasses")
        self._exercise_validation_and_config()
        self._exercise_connection_and_access()
        self._exercise_operation_and_attribute()

    def _exercise_validation_and_config(self) -> None:
        """Exercise one group of structured exception subclasses."""
        try:
            ExamplesFlextUtilitiesEx07FlextExceptionsHelpers.raise_validation_error()
        except e.ValidationError as exc:
            self.audit_check("ValidationError.field", exc.field or "")
            self.audit_check("ValidationError.value", str(exc.value or ""))
            converted: p.Result[bool] = e.fail_validation(
                exc.field or "field",
                error=exc,
            )
            self.audit_check("ValidationError.fail_validation", str(converted.failure))
        try:
            ExamplesFlextUtilitiesEx07FlextExceptionsHelpers.raise_configuration_error()
        except e.ConfigurationError as exc:
            self.audit_check("ConfigurationError.config_key", exc.config_key or "")
            self.audit_check(
                "ConfigurationError.config_source",
                exc.config_source or "",
            )
        try:
            ExamplesFlextUtilitiesEx07FlextExceptionsHelpers.raise_flext_connection_error()
        except e.FlextConnectionError as exc:
            self.audit_check("ConnectionError.host", exc.host or "")
            self.audit_check("ConnectionError.port", exc.port or 0)
            self.audit_check("ConnectionError.timeout", exc.timeout or 0.0)
        try:
            ExamplesFlextUtilitiesEx07FlextExceptionsHelpers.raise_flext_timeout_error()
        except e.FlextTimeoutError as exc:
            self.audit_check("TimeoutError.timeout_seconds", exc.timeout_seconds or 0.0)
            self.audit_check("TimeoutError.operation", exc.operation or "")

    def _exercise_connection_and_access(self) -> None:
        """Exercise one group of structured exception subclasses."""
        try:
            ExamplesFlextUtilitiesEx07FlextExceptionsHelpers.raise_authentication_error()
        except e.AuthenticationError as exc:
            self.audit_check("AuthenticationError.auth_method", exc.auth_method or "")
            self.audit_check("AuthenticationError.user_id", exc.user_id or "")
        try:
            ExamplesFlextUtilitiesEx07FlextExceptionsHelpers.raise_authorization_error()
        except e.AuthorizationError as exc:
            self.audit_check("AuthorizationError.user_id", exc.user_id or "")
            self.audit_check("AuthorizationError.resource", exc.resource or "")
            self.audit_check("AuthorizationError.permission", exc.permission or "")
        try:
            ExamplesFlextUtilitiesEx07FlextExceptionsHelpers.raise_not_found_error()
        except e.NotFoundError as exc:
            self.audit_check("NotFoundError.resource_type", exc.resource_type or "")
            self.audit_check("NotFoundError.resource_id", exc.resource_id or "")
        try:
            ExamplesFlextUtilitiesEx07FlextExceptionsHelpers.raise_conflict_error()
        except e.ConflictError as exc:
            self.audit_check("ConflictError.resource_type", exc.resource_type or "")
            self.audit_check("ConflictError.resource_id", exc.resource_id or "")
            self.audit_check("ConflictError.conflict_reason", exc.conflict_reason or "")

    def _exercise_operation_and_attribute(self) -> None:
        """Exercise one group of structured exception subclasses."""
        try:
            ExamplesFlextUtilitiesEx07FlextExceptionsHelpers.raise_rate_limit_error()
        except e.RateLimitError as exc:
            self.audit_check("RateLimitError.limit", exc.limit or 0)
            self.audit_check("RateLimitError.window_seconds", exc.window_seconds or 0)
            self.audit_check("RateLimitError.retry_after", exc.retry_after or 0.0)
        try:
            ExamplesFlextUtilitiesEx07FlextExceptionsHelpers.raise_circuit_breaker_error()
        except e.CircuitBreakerError as exc:
            self.audit_check("CircuitBreakerError.service_name", exc.service_name or "")
            self.audit_check(
                "CircuitBreakerError.failure_count",
                exc.failure_count or 0,
            )
            self.audit_check(
                "CircuitBreakerError.reset_timeout",
                exc.reset_timeout or 0.0,
            )
        try:
            ExamplesFlextUtilitiesEx07FlextExceptionsHelpers.raise_flext_type_error()
        except e.FlextTypeError as exc:
            self.audit_check(
                "TypeError.expected_type",
                exc.expected_type.__name__ if exc.expected_type else "",
            )
            self.audit_check(
                "TypeError.actual_type",
                exc.actual_type.__name__ if exc.actual_type else "",
            )
        try:
            ExamplesFlextUtilitiesEx07FlextExceptionsHelpers.raise_operation_error()
        except e.OperationError as exc:
            self.audit_check("OperationError.operation", exc.operation or "")
            self.audit_check("OperationError.reason", exc.reason or "")
        try:
            ExamplesFlextUtilitiesEx07FlextExceptionsHelpers.raise_attribute_access_error()
        except e.AttributeAccessError as exc:
            self.audit_check(
                "AttributeAccessError.attribute_name",
                exc.attribute_name or "",
            )
            self.audit_check(
                "AttributeAccessError.attribute_context",
                str(exc.attribute_context or ""),
            )
