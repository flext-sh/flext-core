"""Public examples utilities facade for flext-core.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import FlextUtilities


class ExamplesFlextUtilities(FlextUtilities):
    """Utilities facade for examples."""


u = ExamplesFlextUtilities
__all__: list[str] = ["ExamplesFlextUtilities", "u"]
