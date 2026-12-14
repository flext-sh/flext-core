"""Second class-body part of the lazy namespace.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations


from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import ClassVar



class PartB:
    """Members the namespace resolves from its second part."""

    BETA: ClassVar[str] = "beta"
