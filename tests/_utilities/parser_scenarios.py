"""Parser scenario helpers for flext-core tests.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from tests import c, m

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import ClassVar

    from tests import p


class TestsFlextUtilitiesParserScenarios:
    """Parser scenario helpers."""

    @staticmethod
    def case_insensitive_options() -> p.ParseOptions[bool]:
        """Build case-insensitive parse options for the public parser scenario.

        Returns:
        The resulting ``m.ParseOptions[bool]``.

        """
        return cast("m.ParseOptions[bool]", m.ParseOptions(case_insensitive=True))

    @staticmethod
    def field_name_options() -> p.ParseOptions[bool]:
        """Build field-name parse options for the public parser context scenario.

        Returns:
        The resulting ``m.ParseOptions[bool]``.

        """
        return cast("m.ParseOptions[bool]", m.ParseOptions(field_name="flag"))

    """Centralized parser scenarios - single source of truth."""

    PUBLIC_PARSE_CASES: ClassVar[Sequence[p.Tests.PublicParseCase]] = [
        m.Tests.PublicParseCase(
            name="string-to-int",
            input_value="42",
            target=int,
            should_succeed=True,
            expected_value=42,
            description="Public parse coerces numeric string into int",
        ),
        m.Tests.PublicParseCase(
            name="int-to-str",
            input_value=42,
            target=str,
            should_succeed=True,
            expected_value="42",
            description="Public parse coerces int into string",
        ),
        m.Tests.PublicParseCase(
            name="string-to-float",
            input_value="2.2",
            target=float,
            should_succeed=True,
            expected_value=2.2,
            description="Public parse coerces numeric string into float",
        ),
        m.Tests.PublicParseCase(
            name="string-to-bool",
            input_value=c.ParserBooleanToken.TRUE,
            target=bool,
            should_succeed=True,
            expected_value=True,
            description="Public parse coerces truthy string into bool",
        ),
        m.Tests.PublicParseCase(
            name="none-uses-default",
            input_value=None,
            target=int,
            options=m.ParseOptions(default=7),
            should_succeed=True,
            expected_value=7,
            description="Public parse returns default when value is None",
        ),
        m.Tests.PublicParseCase(
            name="invalid-uses-default-factory",
            input_value="x",
            target=int,
            options=m.ParseOptions(default_factory=lambda: 9),
            should_succeed=True,
            expected_value=9,
            description="Public parse returns default_factory output on failure",
        ),
        m.Tests.PublicParseCase(
            name="enum-exact",
            input_value="inactive",
            target=c.Tests.STATUS_ENUM,
            should_succeed=True,
            expected_value=c.Tests.STATUS_INACTIVE,
            description="Public parse resolves StrEnum exact values",
        ),
        m.Tests.PublicParseCase.model_validate({
            "name": "enum-case-insensitive",
            "input_value": "INACTIVE",
            "target": c.Tests.STATUS_ENUM,
            "options": case_insensitive_options(),
            "should_succeed": True,
            "expected_value": c.Tests.STATUS_INACTIVE,
            "description": "Public parse resolves StrEnum values case-insensitively",
        }),
        m.Tests.PublicParseCase(
            name="model-from-mapping",
            input_value={"name": "parsed", "value": 3},
            target=m.Tests.SampleModel,
            should_succeed=True,
            expected_data={"name": "parsed", "value": 3},
            description="Public parse materializes canonical test model from mapping",
        ),
        m.Tests.PublicParseCase(
            name="invalid-int-fails",
            input_value="x",
            target=int,
            should_succeed=False,
            description="Public parse fails for non-numeric int input",
        ),
        m.Tests.PublicParseCase(
            name="invalid-enum-fails",
            input_value="missing",
            target=c.Tests.STATUS_ENUM,
            should_succeed=False,
            description="Public parse fails for unknown enum values",
        ),
        m.Tests.PublicParseCase(
            name="invalid-model-shape-fails",
            input_value={"bad": "shape"},
            target=m.Tests.SampleModel,
            should_succeed=False,
            description="Public parse fails for invalid model payloads",
        ),
        m.Tests.PublicParseCase.model_validate({
            "name": "invalid-bool-field-context",
            "input_value": "maybe",
            "target": bool,
            "options": field_name_options(),
            "should_succeed": False,
            "error_contains": "flag",
            "description": "Public parse includes field context on bool failure",
        }),
    ]

    LDIF_PARSE_SCENARIOS: ClassVar[Sequence[p.Tests.ParserScenario]] = [
        m.Tests.ParserScenario(
            name="parse_simple_dn",
            parser_method="parse",
            input_data="dn: cn=test,dc=example,dc=com",
            should_succeed=True,
            description="Simple DN parsing",
        ),
        m.Tests.ParserScenario(
            name="parse_with_attributes",
            parser_method="parse",
            input_data="dn: cn=test,dc=example,dc=com\nobjectClass: person\ncn: test",
            should_succeed=True,
            description="DN with attributes",
        ),
        m.Tests.ParserScenario(
            name="parse_invalid_dn",
            parser_method="parse",
            input_data="invalid",
            should_succeed=False,
            error_contains="invalid",
            description="Invalid DN format",
        ),
    ]


__all__: list[str] = ["TestsFlextUtilitiesParserScenarios"]
