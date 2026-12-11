"""Plain class that is no service.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations


class PlainClass:
    """Class with a public function and no service root."""

    def run(self) -> bool:
        """Run plainly."""
        return True


__all__: list[str] = ["PlainClass"]
