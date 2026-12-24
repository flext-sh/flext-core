"""The native logging library, read by every part of the logging family.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import structlog


class FlextUtilitiesLoggingNative:
    """Own the native library below every part that composes or emits events."""

    native_logging = structlog


__all__: list[str] = ["FlextUtilitiesLoggingNative"]
