"""Service example exercising the public ``s`` contract and runtime accessors.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated, override

import examples
import flext_core
from examples import ExamplesFlextShared, m, p, s

if TYPE_CHECKING:
    from examples import t


class ExamplesFlextEchoService(s[str]):
    """Define ``ExamplesFlextEchoService``."""

    payload: Annotated[
        m.Examples.Payload,
        m.Field(description="Payload processed by the example service"),
    ]
    rule_error: Annotated[
        str,
        m.Field(
            description="Optional validation error returned by the example service",
        ),
    ] = ""

    @override
    def execute(self) -> p.Result[str]:
        validation = self.validate_business_rules()
        if validation.failure:
            return examples.r[str].from_failure(validation)
        return examples.r[str].ok(f"echo:{self.payload.text}")

    def service_info(self) -> t.JsonMapping:
        """Provide ``service_info``.

        Returns:
            The resulting ``t.JsonMapping``.

        """
        return {"service": type(self).__name__, "payload": self.payload.text}

    def valid(self) -> bool:
        """Provide ``valid``.

        Returns:
            The resulting ``bool``.

        """
        validation: p.Result[bool] = self.validate_business_rules()
        return validation.success

    def validate_business_rules(self) -> p.Result[bool]:
        """Provide ``validate_business_rules``.

        Returns:
            The resulting ``p.Result[bool]``.

        """
        if self.rule_error:
            return examples.r[bool].fail(self.rule_error)
        return examples.r[bool].ok(value=True)


class ExampleService:
    """Public service example used by documentation snippets."""

    @classmethod
    def run(cls) -> p.Result[str]:
        """Execute the public example service and return its result.

        Returns:
            The resulting ``p.Result[str]``.

        """
        service = ExamplesFlextEchoService(payload=m.Examples.Payload(text="ok"))
        return service.execute()


class _ExampleServiceGolden(ExamplesFlextShared):
    """Golden-file harness for the service example."""

    @override
    def exercise(self) -> None:
        """Exercise service execution, validation, and runtime accessors."""
        service = ExamplesFlextEchoService(payload=m.Examples.Payload(text="ok"))
        validation_failure = ExamplesFlextEchoService(
            payload=m.Examples.Payload(text="ok"),
            rule_error="Failed to validate business_rule: E_RULE",
        )

        self.section("service_core_api")
        execute_result = service.execute()
        failed_validation = validation_failure.validate_business_rules()
        service_runtime = flext_core.FlextContainer.build_service_runtime(service)
        self.audit_check("execute.unwrap", execute_result.unwrap_or(""))
        self.audit_check(
            "execute.unwrap.matches",
            execute_result.unwrap_or("") == "echo:ok",
        )
        self.audit_check("runtime.type", type(service_runtime).__name__)
        self.audit_check("context.type", type(service.context).__name__)
        self.audit_check("settings.type", type(service.settings).__name__)
        self.audit_check("container.type", type(service.container).__name__)
        self.audit_check(
            "validate_business_rules.default.success",
            service.validate_business_rules().success,
        )
        self.audit_check("valid.default", service.valid())
        self.audit_check(
            "validate_business_rules.override.success",
            failed_validation.success,
        )
        self.audit_check(
            "validate_business_rules.override.error",
            failed_validation.error,
        )
        self.audit_check("valid.override", validation_failure.valid())

        self.section("runtime_creation_and_serialization")
        runtime_default = flext_core.FlextContainer.build_service_runtime(service)
        runtime_with_override = flext_core.FlextContainer.build_service_runtime(
            m.RuntimeBootstrapOptions(context=runtime_default.context),
        )
        info = service.service_info()
        self.audit_check(
            "create_runtime.default.context",
            type(runtime_default.context).__name__,
        )
        self.audit_check(
            "create_runtime.full.container",
            type(runtime_with_override.container).__name__,
        )
        self.audit_check(
            "create_runtime.full.settings",
            type(runtime_with_override.settings).__name__,
        )
        self.audit_check("service_info.type", type(info).__name__)
        self.audit_check("service_info.payload", info["payload"])

        self.section("result_and_failures")
        ok_result = service.execute()
        failed_execute = validation_failure.execute()
        self.audit_check("ok.unwrap", ok_result.unwrap_or(""))
        self.audit_check("fail.error", failed_execute.failure)
        self.audit_check("fail.error.message", failed_execute.error)


if __name__ == "__main__":
    _ExampleServiceGolden(caller_file=Path(__file__)).run()
