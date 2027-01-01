"""Decorators example — demonstrates the logging decorator chain pattern.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from examples import p
from examples._utilities.ex_09_flext_decorators import (
    ExamplesFlextUtilitiesEx09FlextDecorators,
)


class Ex09FlextDecorators:
    """Compatibility wrapper expected by examples package exports."""

    @staticmethod
    def run() -> p.Result[str]:
        """Run decorators example.

        Returns:
            The resulting ``p.Result[str]``.

        """
        return ExamplesFlextUtilitiesEx09FlextDecorators.run()


if __name__ == "__main__":
    ExamplesFlextUtilitiesEx09FlextDecorators.main()
