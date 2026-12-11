"""Part whose base is bound by a same-module alias of an imported class.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from .alias_base import AliasBase

Base = AliasBase


class AliasPart(Base):
    """Part extending the alias."""

    OWN = "own"
    SHARED = "part"

