# AUTO-GENERATED FILE — Regenerate with: make check
"""Extracted facade class for guards.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import TypeIs

    from flext_core import p


class _FlextUtilitiesGuardsTypeProtocolSpecs:
    """Calls to ``FlextUtilitiesGuardsTypeProtocolSpecs``."""

    @staticmethod
    def context(
        value: p.ProtocolGuardInput,
    ) -> TypeIs[p.Context]:
        from flext_core._utilities._guards import FlextUtilitiesGuardsTypeProtocolSpecs

        part = FlextUtilitiesGuardsTypeProtocolSpecs
        return part.context(value)

    @staticmethod
    def result_view(
        value: p.AttributeProbe,
    ) -> TypeIs[p.ResultView[p.AttributeProbe]]:
        """Refine an opaque SDK value to the native read-only result shape.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._guards import FlextUtilitiesGuardsTypeProtocolSpecs

        part = FlextUtilitiesGuardsTypeProtocolSpecs
        return part.result_view(value)


class FlextUtilitiesGuards(_FlextUtilitiesGuardsTypeProtocolSpecs):
    """Facade for guards."""


__all__: list[str] = ["FlextUtilitiesGuards"]
