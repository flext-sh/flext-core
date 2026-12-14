"""Text and external-service contract helpers for flext-core tests.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import flext_core
from tests import c, tm

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import ClassVar


class TestsFlextUtilitiesContracts:
    """Text and external-service contract helpers."""

    class Contract:
        """Shared contract for text utility behavior."""

        SAFE_STRING_VALID_CASES: ClassVar[Sequence[tuple[str, str]]] = (
            c.Tests.CORE_SAFE_STRING_VALID_CASES
        )
        SAFE_STRING_INVALID_CASES: ClassVar[Sequence[tuple[str | None, str]]] = (
            c.Tests.CORE_SAFE_STRING_INVALID_CASES
        )
        FORMAT_APP_ID_CASES: ClassVar[Sequence[tuple[str, str]]] = (
            c.Tests.CORE_FORMAT_APP_ID_CASES
        )

        @staticmethod
        def assert_safe_string_valid(raw: str, expected: str) -> None:
            """Assert safe string normalization for valid input."""
            tm.that(flext_core.u.safe_string(raw), eq=expected)

        @staticmethod
        def assert_format_app_id(raw: str, expected: str) -> None:
            """Assert app id formatting behavior."""
            tm.that(flext_core.u.format_app_id(raw), eq=expected)

    @staticmethod
    def assert_safe_string_valid(raw: str, expected: str) -> None:
        """Assert safe string normalization for valid input."""
        TestsFlextUtilitiesContracts.Contract.assert_safe_string_valid(
            raw,
            expected,
        )

    @staticmethod
    def assert_format_app_id(raw: str, expected: str) -> None:
        """Assert app id formatting behavior."""
        tm.that(flext_core.u.format_app_id(raw), eq=expected)


__all__: list[str] = ["TestsFlextUtilitiesContracts"]
