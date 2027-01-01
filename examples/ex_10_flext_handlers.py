"""Handlers example aligned to current stable result contract.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from examples._utilities.ex_10_flext_handlers import (
    ExamplesFlextUtilitiesEx10FlextHandlers,
)

if TYPE_CHECKING:
    from examples import p


class ExamplesFlextHandlers:
    """Compatibility wrapper expected by examples package exports."""

    @staticmethod
    def run() -> p.Result[str]:
        """Run handlers example.

        Returns:
            The resulting ``p.Result[str]``.

        """
        return ExamplesFlextUtilitiesEx10FlextHandlers.run()


if __name__ == "__main__":
    result = ExamplesFlextUtilitiesEx10FlextHandlers.run()
    if not result.success:
        msg = "handler example failed"
        raise RuntimeError(msg)
