"""Structured logging with context propagation and dependency injection.

Family module for ``FlextUtilitiesLogging``: the composed class lives inside
its private family package so canonical facade files import it from a
private-family origin (ENFORCE-046); the root ``loggings.py`` namespace
module re-exports the single canonical binding.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core._utilities._logging.entrypoints import FlextUtilitiesLoggingEntrypoints


class FlextUtilitiesLogging(FlextUtilitiesLoggingEntrypoints):
    """Typed direct entrypoints over the native structlog composition."""


__all__: tuple[str, ...] = ("FlextUtilitiesLogging",)
