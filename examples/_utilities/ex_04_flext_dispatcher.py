"""Utilities for relocated helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from examples import p, r, t


class ExamplesFlextUtilitiesEx04FlextDispatcher:
    """Utilities for relocated helpers."""

    @staticmethod
    def no_route_handler(
        message: p.Routable,
    ) -> t.JsonPayload | p.ResultView[t.JsonPayload] | None:
        _ = message
        return r[str].ok("no-route")


__all__: list[str] = ["ExamplesFlextUtilitiesEx04FlextDispatcher"]
