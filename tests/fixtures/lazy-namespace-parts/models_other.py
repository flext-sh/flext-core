"""Sibling part that must stay unimported while the owner resolves.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations


from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import ClassVar



class ModelsOther:
    """Public member never read by the tests."""

    DELTA: ClassVar[str] = "delta"
