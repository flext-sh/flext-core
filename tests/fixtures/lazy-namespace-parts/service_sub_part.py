"""Part whose base is a subscripted flext_core service.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import ClassVar

from flext_core import FlextService


class PartSub(FlextService[bool]):
    """Part extending a subscripted service base."""

    OWN: ClassVar[str] = "own"
