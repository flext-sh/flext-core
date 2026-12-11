"""Part whose base a lazy package re-exports.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from .pkg_lazy import PkgBase


class PkgPart(PkgBase):
    """Part extending the lazily exported base."""

    OWN = "own"
    SHARED = "part"

