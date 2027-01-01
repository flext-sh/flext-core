"""Utilities for relocated helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent
from typing import cast

from flext_core import u
from tests import c, p, r


class TestsFlextUtilitiesUtilitiesProjectMetadataRead:
    """Utilities for relocated helpers."""

    @staticmethod
    def read(root: Path) -> p.ResultView[p.ProjectMetadata]:
        """Read project metadata through the canonical owner chain.

        Returns:
        The resulting ``p.ResultView[p.ProjectMetadata]``.

        """
        resolved = root.resolve()
        try:
            document = u.read_project_document_cached(resolved)
            meta = u.build_project_metadata(resolved, document)
        except (OSError, ValueError) as exc:
            return cast(
                "p.ResultView[p.ProjectMetadata]",
                r[p.ProjectMetadata].fail(
                    f"cannot read project metadata from {resolved}: {exc}",
                    exception=exc,
                ),
            )
        return cast("p.ResultView[p.ProjectMetadata]", r[p.ProjectMetadata].ok(meta))

    @staticmethod
    def write_pyproject(tmp_path: Path, body: str) -> Path:
        """Write a pyproject document under the test root.

        Returns:
        The test root path.

        """
        (tmp_path / c.PYPROJECT_FILENAME).write_text(
            dedent(body).lstrip(), encoding="utf-8"
        )
        return tmp_path


__all__: list[str] = ["TestsFlextUtilitiesUtilitiesProjectMetadataRead"]
