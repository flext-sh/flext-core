"""Diamond hierarchy over two levels of bases.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations


class DiamondRoot:
    ROOT = "root"
    BOTH = "root"


class DiamondLeft(DiamondRoot):
    BOTH = "left"
    LEFT = "left"


class DiamondRight(DiamondRoot):
    BOTH = "right"
    RIGHT = "right"


class DiamondTop(DiamondLeft, DiamondRight):
    TOP = "top"
