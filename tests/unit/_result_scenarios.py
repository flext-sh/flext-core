"""Shared r scenario fixtures for split result tests.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum, unique
from typing import Annotated, ClassVar

from tests import m, t


class TestsFlextResultScenarios:
    """Shared r scenario fixtures for split result tests."""

    @unique
    class TestsFlextResultOperationType(StrEnum):
        """Result operation test scenario types."""

        CREATION_SUCCESS = "creation_success"
        CREATION_FAILURE = "creation_failure"
        UNWRAP = "unwrap"
        UNWRAP_OR = "unwrap_or"
        MAP = "map"
        FLAT_MAP = "flat_map"
        FILTER = "filter"
        ALT = "alt"
        LASH = "lash"
        OR_OPERATOR = "or_operator"
        BOOL_CONVERSION = "bool_conversion"
        RAILWAY_COMPOSITION = "railway_composition"

    class ResultScenario(m.BaseModel):
        """Generic result scenario for r tests."""

        model_config: ClassVar[t.ConfigDict] = m.ConfigDict(frozen=True)
        name: Annotated[str, m.Field(description="Result scenario name")]
        operation_type: Annotated[
            TestsFlextResultScenarios.TestsFlextResultOperationType,
            m.Field(description="Result operation type"),
        ]
        value: Annotated[
            t.JsonValue,
            m.Field(description="Input value for result operation"),
        ]
        is_success_expected: Annotated[
            bool,
            m.Field(description="Expected success state"),
        ] = True
        expected_result: Annotated[
            t.JsonValue | None,
            m.Field(description="Optional expected result payload"),
        ] = None


STRING_SCENARIOS: Sequence[TestsFlextResultScenarios.ResultScenario] = [
    TestsFlextResultScenarios.ResultScenario(
        name="creation_success_string",
        operation_type=TestsFlextResultScenarios.TestsFlextResultOperationType.CREATION_SUCCESS,
        value="success",
    ),
    TestsFlextResultScenarios.ResultScenario(
        name="creation_failure_message",
        operation_type=TestsFlextResultScenarios.TestsFlextResultOperationType.CREATION_FAILURE,
        value="error message",
        is_success_expected=False,
    ),
    TestsFlextResultScenarios.ResultScenario(
        name="unwrap_or_success",
        operation_type=TestsFlextResultScenarios.TestsFlextResultOperationType.UNWRAP_OR,
        value="value",
    ),
    TestsFlextResultScenarios.ResultScenario(
        name="unwrap_or_failure",
        operation_type=TestsFlextResultScenarios.TestsFlextResultOperationType.UNWRAP_OR,
        value="error",
        is_success_expected=False,
    ),
    TestsFlextResultScenarios.ResultScenario(
        name="map_failure",
        operation_type=TestsFlextResultScenarios.TestsFlextResultOperationType.MAP,
        value="error",
        is_success_expected=False,
    ),
    TestsFlextResultScenarios.ResultScenario(
        name="flat_map_failure",
        operation_type=TestsFlextResultScenarios.TestsFlextResultOperationType.FLAT_MAP,
        value="error",
        is_success_expected=False,
    ),
    TestsFlextResultScenarios.ResultScenario(
        name="alt_success",
        operation_type=TestsFlextResultScenarios.TestsFlextResultOperationType.ALT,
        value="success",
    ),
    TestsFlextResultScenarios.ResultScenario(
        name="alt_failure",
        operation_type=TestsFlextResultScenarios.TestsFlextResultOperationType.ALT,
        value="original_error",
        is_success_expected=False,
    ),
    TestsFlextResultScenarios.ResultScenario(
        name="lash_success",
        operation_type=TestsFlextResultScenarios.TestsFlextResultOperationType.LASH,
        value="success",
    ),
    TestsFlextResultScenarios.ResultScenario(
        name="lash_failure",
        operation_type=TestsFlextResultScenarios.TestsFlextResultOperationType.LASH,
        value="error",
        is_success_expected=False,
    ),
    TestsFlextResultScenarios.ResultScenario(
        name="or_operator_success",
        operation_type=TestsFlextResultScenarios.TestsFlextResultOperationType.OR_OPERATOR,
        value="value",
    ),
    TestsFlextResultScenarios.ResultScenario(
        name="or_operator_failure",
        operation_type=TestsFlextResultScenarios.TestsFlextResultOperationType.OR_OPERATOR,
        value="error",
        is_success_expected=False,
    ),
]
INT_SCENARIOS: Sequence[TestsFlextResultScenarios.ResultScenario] = [
    TestsFlextResultScenarios.ResultScenario(
        name="unwrap_success",
        operation_type=TestsFlextResultScenarios.TestsFlextResultOperationType.UNWRAP,
        value=42,
    ),
    TestsFlextResultScenarios.ResultScenario(
        name="map_success",
        operation_type=TestsFlextResultScenarios.TestsFlextResultOperationType.MAP,
        value=5,
    ),
    TestsFlextResultScenarios.ResultScenario(
        name="flat_map_success",
        operation_type=TestsFlextResultScenarios.TestsFlextResultOperationType.FLAT_MAP,
        value=5,
    ),
    TestsFlextResultScenarios.ResultScenario(
        name="filter_passes",
        operation_type=TestsFlextResultScenarios.TestsFlextResultOperationType.FILTER,
        value=10,
    ),
    TestsFlextResultScenarios.ResultScenario(
        name="filter_fails",
        operation_type=TestsFlextResultScenarios.TestsFlextResultOperationType.FILTER,
        value=3,
        is_success_expected=False,
    ),
    TestsFlextResultScenarios.ResultScenario(
        name="railway_composition",
        operation_type=TestsFlextResultScenarios.TestsFlextResultOperationType.RAILWAY_COMPOSITION,
        value=5,
    ),
]
BOOL_SCENARIOS: Sequence[TestsFlextResultScenarios.ResultScenario] = [
    TestsFlextResultScenarios.ResultScenario(
        name="bool_conversion_success",
        operation_type=TestsFlextResultScenarios.TestsFlextResultOperationType.BOOL_CONVERSION,
        value=True,
    ),
    TestsFlextResultScenarios.ResultScenario(
        name="bool_conversion_failure",
        operation_type=TestsFlextResultScenarios.TestsFlextResultOperationType.BOOL_CONVERSION,
        value=False,
    ),
]

__all__: list[str] = ["TestsFlextResultScenarios"]
