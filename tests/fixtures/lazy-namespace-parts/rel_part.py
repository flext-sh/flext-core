"""Part whose base is bound by a relative import inside a package init.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from .rel_pkg import RelBase


class RelPart(RelBase):
    """Part extending the base the package init binds."""

    OWN = "own"

