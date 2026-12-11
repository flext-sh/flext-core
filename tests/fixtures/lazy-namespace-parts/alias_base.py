"""Base class a part reaches through a module alias.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations


class AliasBase:
    """Base owning one member and one member the part overrides."""

    BASE = "base"
    SHARED = "base"

