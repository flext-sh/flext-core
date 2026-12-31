"""Utilities for relocated helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import sys
from pathlib import Path


class TestsFlextUtilitiesLazyCycle:
    """Utilities for relocated helpers."""

    @staticmethod
    def drop_modules(prefix: str) -> None:
        """Remove every imported module of ``prefix`` from the interpreter."""
        for name in [
            n for n in sys.modules if n == prefix or n.startswith(f"{prefix}.")
        ]:
            sys.modules.pop(name, None)

    @staticmethod
    def write_package(root: Path, name: str, sources: dict[str, str]) -> None:
        """Write a real package tree under ``root``."""
        package = root / name
        package.mkdir()
        for module, source in sources.items():
            (package / module).write_text(source, encoding="utf-8")


__all__: list[str] = ["TestsFlextUtilitiesLazyCycle"]
