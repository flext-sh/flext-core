"""Parts the lazy decoder cannot follow.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations


class Meta(type):
    pass


class MetaPart(metaclass=Meta):
    META_VALUE = "meta"


class SecondPart:
    SECOND = "second"
