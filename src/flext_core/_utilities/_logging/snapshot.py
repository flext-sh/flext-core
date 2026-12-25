"""The mutable values of the elected process-wide logging state.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flext_core import p
    from flext_core._utilities._logging import FlextUtilitiesLoggingAsyncWriter


class FlextUtilitiesLoggingSnapshot:
    """Hold what the state part elected; no utility facade inherits it."""

    def __init__(self) -> None:
        """Initialize an unelected state."""
        self.runtime_settings: p.LoggingSettings | None = None
        self.options: p.StructlogOptions | None = None
        self.threshold: int | None = None
        self.async_writer: FlextUtilitiesLoggingAsyncWriter | None = None


__all__: list[str] = ["FlextUtilitiesLoggingSnapshot"]
