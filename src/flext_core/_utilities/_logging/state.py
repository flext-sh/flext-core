"""Single typed owner of the elected process-wide logging state.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import flext_core
from flext_core._utilities._logging import FlextUtilitiesLoggingSnapshot

if TYPE_CHECKING:
    from typing import ClassVar

    from flext_core import p


class FlextUtilitiesLoggingState:
    """Hold elected settings, options, threshold and the shared async writer."""

    _current: ClassVar[FlextUtilitiesLoggingSnapshot | None] = None

    @staticmethod
    def current() -> FlextUtilitiesLoggingSnapshot:
        """Return the one elected state owned by this part.

        Returns:
            The process-wide logging state.

        """
        if FlextUtilitiesLoggingState._current is None:
            FlextUtilitiesLoggingState._current = FlextUtilitiesLoggingSnapshot()
        return FlextUtilitiesLoggingState._current

    @classmethod
    def configure_logging_state(
        cls,
        settings: p.LoggingSettings,
        options: p.StructlogOptions,
        threshold: int,
    ) -> None:
        """Publish the state owned by the shared logging configuration."""
        _ = cls
        state = FlextUtilitiesLoggingState.current()
        state.runtime_settings = settings
        state.options = options
        state.threshold = threshold

    @classmethod
    def logging_settings(cls) -> p.LoggingSettings:
        """Return the elected application provider, or the actual Core settings."""
        selected = FlextUtilitiesLoggingState.current().runtime_settings
        return (
            selected
            if selected is not None
            else flext_core.FlextSettings.fetch_global()
        )

    @classmethod
    def logging_options(cls) -> p.StructlogOptions:
        """Return the active composition for scoped lifecycle restoration."""
        selected = FlextUtilitiesLoggingState.current().options
        return selected if selected is not None else flext_core.m.StructlogOptions()


__all__: list[str] = ["FlextUtilitiesLoggingState"]
