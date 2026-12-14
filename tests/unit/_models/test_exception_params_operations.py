"""Behavioral tests for the exception-parameter model public contract.

Exercises only the public surface of the ``m.*ErrorParams`` models: field
values, serialization, roundtrip, ``extra="forbid"`` / strict validation, the
``connection_target`` computed value, and inherited fields. No private
attribute access, no patching, no collaborator spying.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import flext_infra
import pytest

from tests import c, m, p, t, tm
from tests.unit._models._exception_params_support import (
    TestsFlextModelsExceptionParamsSupport,
)


class TestsFlextCoreExceptionParamsOperations:
    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "model_cls",
        TestsFlextModelsExceptionParamsSupport.ALL_PARAMS_MODELS,
        ids=TestsFlextModelsExceptionParamsSupport.ALL_PARAMS_IDS,
    )
    def test_no_arg_construction_yields_all_none_fields(
        model_cls: t.ModelClass[t.BaseModelType],
    ) -> None:
        instance = model_cls()
        for value in instance.model_dump().values():
            tm.that(value, none=True)

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "model_cls",
        TestsFlextModelsExceptionParamsSupport.ALL_PARAMS_MODELS,
        ids=TestsFlextModelsExceptionParamsSupport.ALL_PARAMS_IDS,
    )
    def test_unknown_field_is_rejected(
        model_cls: t.ModelClass[t.BaseModelType],
    ) -> None:
        with flext_infra.FlextInfraTestRunner.nodes.raises(c.ValidationError):
            model_cls.model_validate({"bogus_field": "nope"})

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("expected", "actual"),
        [("str", "int"), (c.Action.LIST, "dict"), ("BaseModel", "NoneType")],
        ids=["str-int", "list-dict", "model-none"],
    )
    def test_type_error_params_exposes_expected_and_actual(
        expected: str,
        actual: str,
    ) -> None:
        params = m.TypeErrorParams(expected_type=expected, actual_type=actual)
        tm.that(params.expected_type, eq=expected)
        tm.that(params.actual_type, eq=actual)

    @staticmethod
    def test_operation_error_params_serialize_field_values() -> None:
        params = m.OperationErrorParams(operation="save_state", reason="disk_full")
        data = params.model_dump()
        tm.that(data[c.ContextScope.OPERATION], eq="save_state")
        tm.that(data["reason"], eq="disk_full")

    @staticmethod
    def test_attribute_access_error_params_preserve_mapping_context() -> None:
        params = m.AttributeAccessErrorParams(
            attribute_name="token",
            attribute_context={"owner": c.ContextScope.SESSION},
        )
        tm.that(params.attribute_name, eq="token")
        tm.that(params.attribute_context, eq={"owner": c.ContextScope.SESSION})

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("host", "port", "expected_target"),
        [
            ("db.internal", 5432, "db.internal:5432"),
            ("db.internal", None, "db.internal"),
            (None, None, "unknown"),
        ],
        ids=["host-port", "host-only", "neither"],
    )
    def test_connection_target_formats_host_and_port(
        host: str | None,
        port: int | None,
        expected_target: str,
    ) -> None:
        params = m.ConnectionErrorParams(host=host, port=port)
        tm.that(params.connection_target, eq=expected_target)

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("model_cls", "payload"),
        [
            (m.ValidationErrorParams, {"field": 123}),
            (m.ConnectionErrorParams, {"host": "h", "port": "5432"}),
            (m.TypeErrorParams, {"expected_type": 1}),
        ],
        ids=["field-int", "port-str", "expected-type-int"],
    )
    def test_strict_typing_rejects_wrong_type(
        model_cls: t.ModelClass[t.BaseModelType],
        payload: t.JsonMapping,
    ) -> None:
        with flext_infra.FlextInfraTestRunner.nodes.raises(c.ValidationError):
            model_cls.model_validate(payload)

    @staticmethod
    def test_assignment_revalidates_field_type() -> None:
        params = m.ValidationErrorParams(field="email")
        wrong_value = 123
        tm.rejects_assignment(params, "field", wrong_value, expected=c.ValidationError)

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "params",
        [
            m.ConnectionErrorParams(host="db.internal", port=5432, timeout=5),
            m.AuthorizationErrorParams(
                user_id="u-1",
                resource="docs:secret",
                permission="read",
            ),
            m.RateLimitErrorParams(limit=1000, window_seconds=3600, retry_after=2.5),
        ],
        ids=["connection", "authorization", "rate-limit"],
    )
    def test_model_dump_roundtrip_preserves_values(params: p.ParamsModel) -> None:
        if not isinstance(params, m.BaseModel):
            pytest.fail("exception params must be a Pydantic model")
        rebuilt = type(params).model_validate(params.model_dump())
        tm.that(rebuilt.model_dump(), eq=params.model_dump())
