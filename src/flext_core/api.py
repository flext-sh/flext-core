"""Public API facade for flext-core.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_core._services import FlextServiceDispatcher, FlextServiceRegistry


class FlextCore(
    FlextServiceRegistry,
    FlextServiceDispatcher,
):
    """Public flext-core facade — pure cooperative MRO."""


if TYPE_CHECKING:
    core: FlextCore


def __getattr__(name: str) -> FlextCore:
    """Resolve the core singleton only when it is read.

    Returns:
        The validated process-wide singleton.

    Raises:
        AttributeError: For any other name.

    """
    if name == "core":
        return FlextCore.fetch_global()
    raise AttributeError(name)


__all__: list[str] = ["FlextCore", "core"]
