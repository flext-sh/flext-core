"""Process environment operations for Core utilities.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping


class FlextUtilitiesSettingsEnvironment:
    """Resolve the inherited process environment for consumers."""

    @staticmethod
    def resolve_process_environment() -> Mapping[str, str]:
        """Resolve the inherited process environment as a plain string mapping.

        Returns:
            The resulting ``Mapping[str, str]``.

        """
        return dict(os.environ)


__all__: list[str] = ["FlextUtilitiesSettingsEnvironment"]
