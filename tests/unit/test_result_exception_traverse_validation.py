"""Behavioral tests for r traverse, validation, and exception carrying.

All assertions target the public FlextResult contract (success/failure,
value, error, exception, combinators) and the FlextExceptions family via
from_validation. No private attributes or internal collaborators are touched.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections import UserDict
from typing import Never, override
from zoneinfo import ZoneInfo

import flext_infra

from tests import TestsFlextUtilities, c, d, e, h, m, p, r, t, tm, u


class TestsFlextCoreResultExceptionTraverseValidation(
    TestsFlextUtilities.TestsFlextResultExceptionCarrying,
):
    """Tests for ``FlextCoreResultExceptionTraverseValidation``."""

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "raised",
        [ValueError("item error"), TypeError("bad type"), KeyError("missing")],
    )
    def test_traverse_fail_fast_carries_originating_failure_exception(
        raised: Exception,
    ) -> None:
        # Arrange
        """Test traverse fail fast carries originating failure exception."""
        rejected = 2

        def process(value: int) -> p.Result[int]:
            if value == rejected:
                return r[int].fail("boom", exception=raised)
            return r[int].ok(value * 2)

        # Act
        result = r[int].traverse([1, 2, 3], process, fail_fast=True)

        # Assert
        tm.ok(result.failure)
        tm.ok(result.exception is raised)

    @staticmethod
    def test_traverse_fail_fast_wraps_callback_exception() -> None:
        # Arrange
        """Test traverse fail fast wraps callback exception."""
        exc = RuntimeError("traverse callback failed")
        rejected = 2

        def process(value: int) -> p.Result[int]:
            if value == rejected:
                raise exc
            return r[int].ok(value * 2)

        # Act
        result = r[int].traverse([1, 2, 3], process, fail_fast=True)

        # Assert
        tm.ok(result.failure)
        tm.ok(result.exception is exc)
        tm.that(result.error, eq=str(exc))

    @staticmethod
    def test_traverse_fail_fast_all_success_returns_mapped_sequence() -> None:
        # Arrange
        """Test traverse fail fast all success returns mapped sequence."""

        def double(value: int) -> p.Result[int]:
            return r[int].ok(value * 2)

        # Act
        result = r[int].traverse([1, 2, 3], double, fail_fast=True)

        # Assert
        tm.ok(result.success)
        tm.that(list(result.value), eq=[2, 4, 6])
        tm.that(result.exception, none=True)

    @staticmethod
    def test_traverse_accumulate_reports_every_failure() -> None:
        # Arrange
        """Test traverse accumulate reports every failure."""
        rejected = 3

        def process(value: int) -> p.Result[int]:
            if value == 1:
                return r[int].fail("error 1", exception=ValueError("error 1"))
            if value == rejected:
                return r[int].fail("error 2", exception=TypeError("error 2"))
            return r[int].ok(value * 2)

        # Act
        result = r[int].traverse([1, 2, 3], process, fail_fast=False)

        # Assert
        tm.ok(result.failure)
        tm.that(result.error, none=False)
        tm.that(result.error, has=["error 1", "error 2"])

    @staticmethod
    def test_traverse_accumulate_reports_every_callback_exception() -> None:
        # Arrange
        """Test traverse accumulate reports every callback exception."""

        def process(value: int) -> p.Result[int]:
            if value in {1, 3}:
                msg = f"callback error {value}"
                raise RuntimeError(msg)
            return r[int].ok(value * 2)

        # Act
        result = r[int].traverse([1, 2, 3], process, fail_fast=False)

        # Assert
        tm.ok(result.failure)
        tm.that(result.error, none=False)
        tm.that(result.error, has=["callback error 1", "callback error 3"])

    @staticmethod
    def test_traverse_accumulate_all_success_returns_mapped_sequence() -> None:
        # Arrange
        """Test traverse accumulate all success returns mapped sequence."""

        def double(value: int) -> p.Result[int]:
            return r[int].ok(value * 2)

        # Act
        result = r[int].traverse([1, 2, 3], double, fail_fast=False)

        # Assert
        tm.ok(result.success)
        tm.that(list(result.value), eq=[2, 4, 6])

    @staticmethod
    def test_from_validation_failure_carries_validation_error() -> None:
        # Arrange
        """Test from validation failure carries validation error."""
        invalid = {"name": "Alice", "age": "not_an_int"}

        # Act
        result = r[
            TestsFlextUtilities.TestsFlextResultExceptionCarrying.UserModel
        ].from_validation(
            invalid,
            TestsFlextUtilities.TestsFlextResultExceptionCarrying.UserModel,
        )

        # Assert
        tm.ok(result.failure)
        tm.that(result.exception, none=False)
        tm.that(result.exception, is_=c.ValidationError)

    @staticmethod
    def test_every_validation_route_omits_the_rejected_input() -> None:
        """No route repeats the rejected value; all name the field and rule."""
        model = m.Tests.DispatchRequest
        rejected = "rejected-credential"
        payload: t.JsonDict = {
            "command_name": [rejected],
            "tenant": "acme",
            "environment": "dev",
        }

        for result in (
            r[model].from_validation(payload, model),
            r[t.JsonDict].ok(payload).to_model(model),
            u.parse_model(payload, model),
        ):
            tm.fail(result)
            tm.that(str(result.exception), has=rejected)
            tm.that(result.error, has="command_name", lacks=rejected)
            tm.that(str(result.error_data), has="string_type", lacks=rejected)
            tm.that(result.error_code, eq=c.ErrorCode.VALIDATION_ERROR)

    @staticmethod
    def test_every_exception_route_omits_the_rejected_input() -> None:
        """A validation error raised anywhere becomes a failure without its input."""
        model = m.Tests.DispatchRequest
        rejected = "rejected-credential"
        payload: t.JsonDict = {
            "command_name": [rejected],
            "tenant": "acme",
            "environment": "dev",
        }

        def reject() -> m.Tests.DispatchRequest:
            return model.model_validate(payload)

        def reject_item(_item: int) -> p.Result[int]:
            _ = reject()
            return r[int].ok(0)

        with flext_infra.FlextInfraTestRunner.nodes.raises(c.ValidationError) as raised:
            _ = reject()
        error = raised.value
        validated: p.Result[m.Tests.DispatchRequest] = e.fail_validation(error=error)
        operated: p.Result[int] = e.fail_operation("parse", error)

        for result in (
            u.validate_value(model, payload),
            validated,
            operated,
            r[int].fail(e.error_text(error), exception=error),
            r[int].fail_op("parse", error),
            r[model].create_from_callable(reject),
            r[model].safe(reject)(),
            r[int].ok(1).map(lambda _item: reject()),
            r[int].ok(1).flat_map(reject_item),
            r[int].traverse([1], reject_item),
            r[int].traverse([1], reject_item, fail_fast=False),
            r[int].with_resource(reject, lambda _request: r[int].ok(0)),
            d.railway()(reject)(),
        ):
            tm.fail(result)
            tm.that(result.error, has="command_name", lacks=rejected)
            tm.that(str(result.error_data), lacks=rejected)

    @staticmethod
    def test_unknown_union_tag_is_named_by_its_rule_only() -> None:
        """Pydantic writes the received tag in the message; the failure does not."""
        rejected = "rejected-credential"

        result = u.validate_value(
            m.Tests.SchemaOwnerVariantCell, {"variant": {"kind": rejected}}
        )

        tm.fail(result)
        tm.that(str(result.exception), has=rejected)
        tm.that(result.error, has="union_tag_invalid", lacks=rejected)
        tm.that(str(result.error_data), lacks=rejected)

    @staticmethod
    def test_native_rules_that_quote_the_input_are_named_only() -> None:
        """A message that quotes the input is replaced by the name of its rule."""
        rejected = "rejected-credential"

        class Unreadable(UserDict[str, int]):
            """Mapping whose items cannot be read."""

            @override
            def items(self) -> Never:
                raise ValueError(rejected)

        for result, rule in (
            (u.validate_value(ZoneInfo, rejected), "zoneinfo_str"),
            (u.validate_value(dict[str, int], Unreadable(a=1)), "mapping_type"),
        ):
            tm.fail(result)
            tm.that(str(result.exception), has=rejected)
            tm.that(result.error, has=rule, lacks=rejected)

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "service", [{"rejected-credential"}]
    )
    def test_refused_registration_omits_the_rejected_service(
        clean_container: p.Container, service: p.RegisterableService
    ) -> None:
        """The container names the registration it refused, not the value."""
        with flext_infra.FlextInfraTestRunner.nodes.raises(e.ValidationError) as failed:
            _ = clean_container.bind("refused-service", service)
        tm.that(str(failed.value), has="refused-service", lacks="rejected-credential")

    @staticmethod
    def test_raised_errors_omit_the_rejected_input() -> None:
        """The decorators raise without the rejected value."""
        rejected = "rejected-credential"

        @d.retry(max_attempts=1)
        def retried() -> m.Tests.DispatchRequest:
            return m.Tests.DispatchRequest.model_validate({"tenant": [rejected]})

        @d.timeout(timeout_seconds=0)
        def timed() -> m.Tests.DispatchRequest:
            return m.Tests.DispatchRequest.model_validate({"tenant": [rejected]})

        for operation in (retried, timed):
            with flext_infra.FlextInfraTestRunner.nodes.raises(
                e.FlextTimeoutError
            ) as raised:
                _ = operation()
            tm.that(str(raised.value.metadata), has="tenant", lacks=rejected)

    @staticmethod
    def test_handler_pipeline_omits_the_rejected_input() -> None:
        """A handler that raises a validation error fails without its input."""
        rejected = "rejected-credential"

        class RejectingHandler(h[str, str]):
            """Handler whose execution rejects its payload."""

            @override
            def handle(self, message: str) -> p.Result[str]:
                _ = m.Tests.DispatchRequest.model_validate({"tenant": [rejected]})
                return r[str].ok(message)

        result = RejectingHandler().dispatch_message("message")

        tm.fail(result)
        tm.that(result.error, has="tenant", lacks=rejected)

    @staticmethod
    def test_log_fields_omit_the_rejected_input(
        capsys: t.Tests.CaptureFixture[str],
    ) -> None:
        """An exception sent as a log field is written without its input."""
        rejected = "rejected-credential"
        error = tm.not_none(
            u.validate_value(m.Tests.DispatchRequest, {"tenant": [rejected]}).exception
        )
        original_settings, original_options = u.logging_settings(), u.logging_options()
        try:
            u.configure_structlog(
                settings=m.StructlogOptions(async_logging=False),
                runtime_settings=u.resolve_logging_settings(log_level=c.LogLevel.ERROR),
            )
            logger = u.create_module_logger("tests.rejected.input")
            _ = logger.error("sent as a field", error=error)
            tm.that(capsys.readouterr().err, has="tenant", lacks=rejected)
            _ = logger.error("sent as an argument: %s", error)
            tm.that(capsys.readouterr().err, has="tenant", lacks=rejected)
            _ = logger.error("other errors keep their form: %r", ValueError("boom"))
            tm.that(capsys.readouterr().err, has="ValueError('boom')")
            context = logger.build_exception_context(
                exception=error, exc_info=False, context={}
            )
            tm.that(str(context["exception_message"]), has="tenant", lacks=rejected)
        finally:
            u.configure_structlog(
                settings=original_options, runtime_settings=original_settings
            )

    @staticmethod
    def test_from_validation_success_returns_populated_model() -> None:
        # Arrange
        """Test from validation success returns populated model."""
        valid: t.JsonDict = {"name": "Alice", "age": 30}

        # Act
        result = r[
            TestsFlextUtilities.TestsFlextResultExceptionCarrying.UserModel
        ].from_validation(
            valid,
            TestsFlextUtilities.TestsFlextResultExceptionCarrying.UserModel,
        )

        # Assert
        tm.ok(result.success)
        user = result.value
        tm.that(user.name, eq="Alice")
        tm.that(user.age, eq=30)
        tm.that(result.exception, none=True)

    @staticmethod
    def test_success_error_is_none_and_yields_fallback() -> None:
        # Arrange / Act
        """Test success error is none and yields fallback."""
        result = r[int].ok(42)

        # Assert
        tm.that(result.error, none=True)
        tm.that(result.error or "fallback", eq="fallback")

    @staticmethod
    def test_failure_error_message_is_preserved() -> None:
        # Arrange / Act
        """Test failure error message is preserved."""
        result: p.Result[int] = r[int].fail("error message")

        # Assert
        tm.that(result.error or "fallback", eq="error message")

    @staticmethod
    def test_failure_preserves_both_error_message_and_exception() -> None:
        # Arrange
        """Test failure preserves both error message and exception."""
        exc = RuntimeError("runtime error")

        # Act
        result: p.Result[int] = r[int].fail("error", exception=exc)

        # Assert
        tm.that(result.error, eq="error")
        tm.ok(result.exception is exc)

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("value", "expected"),
        [(True, True), (False, False), (42, 42)],
    )
    def test_ok_reports_success_and_wraps_value(
        *,
        value: bool | int,
        expected: bool | int,
    ) -> None:
        # Arrange / Act
        """Test ok reports success and wraps value."""
        result = r[bool | int].ok(value)

        # Assert
        tm.ok(result.success)
        tm.that(result.value, eq=expected)
        tm.that(result.exception, none=True)
