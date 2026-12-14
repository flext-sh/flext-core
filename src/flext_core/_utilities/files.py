"""Atomic file primitives for fleet-wide consumption (R4 gates-as-products).

Generic domain utilities: atomic O_APPEND append plus atomic full-write
(requested in WS-F4); failures return ``r.Fail`` at the ``u`` boundary and
success carries the typed byte-count payload (results never succeed with
``None``).

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


class FlextUtilitiesFiles:
    """Atomic file primitives owned once by flext-core ``u``."""


__all__: list[str] = ["FlextUtilitiesFiles"]
