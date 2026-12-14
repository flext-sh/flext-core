"""Owner part of the lazy namespace read by a model instance.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations


from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import ClassVar



class ModelsOwner:
    """Public member the model instance resolves."""

    GAMMA: ClassVar[str] = "gamma"
