"""Part whose body names a member the live class no longer stores.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations


from dataclasses import dataclass, field


class FactoryBase:
    ITEMS = "base"


@dataclass
class FactoryPart(FactoryBase):
    ITEMS: list[int] = field(default_factory=list)  # type: ignore[assignment]
    OTHER = "other"
