"""Utilities for relocated helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from pathlib import Path


class TestsFlextUtilitiesVersion:
    """Utilities for relocated helpers."""

    @staticmethod
    def write_version_metadata(tmp_path: Path, version: str) -> Path:
        """Write the ``flext-version-contract`` dist-info METADATA for ``version``.

        Returns:
        The created dist-info directory path.

        """
        distribution_path = tmp_path / "flext_version_contract.dist-info"
        distribution_path.mkdir()
        (distribution_path / "METADATA").write_text(
            "\n".join((
                "Metadata-Version: 2.4",
                "Name: flext-version-contract",
                f"Version: {version}",
                "",
            )),
            encoding="utf-8",
        )
        return distribution_path


__all__: list[str] = ["TestsFlextUtilitiesVersion"]
