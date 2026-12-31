"""Utilities for relocated helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from examples import p, r


class ExamplesFlextUtilitiesEx10FlextHandlers:
    """Utilities for relocated helpers."""

    @staticmethod
    def run() -> p.Result[str]:
        """Return a successful handler-like response.

        Returns:
        A successful handler-like response.

        """
        return r[str].ok("handler-example")


__all__: list[str] = ["ExamplesFlextUtilitiesEx10FlextHandlers"]
