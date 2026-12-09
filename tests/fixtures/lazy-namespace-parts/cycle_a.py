"""Part whose base is a from-re-export cycle.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations


from .cycle_b import Loop


class CyclePart(Loop):
    CYCLE = "cycle"
