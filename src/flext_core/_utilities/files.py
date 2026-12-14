"""Atomic file primitives for fleet-wide consumption (R4 gates-as-products).

Generic domain utilities: atomic O_APPEND append plus atomic full-write
(requested in WS-F4); failures return ``r.Fail`` at the ``u`` boundary and
success carries the typed byte-count payload (results never succeed with
``None``).

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, cast

import flext_core

if TYPE_CHECKING:
    from flext_core import p


class FlextUtilitiesFiles:
    """Atomic file primitives owned once by flext-core ``u``."""

    @staticmethod
    def write_atomic(
        path: Path,
        data: str,
        *,
        encoding: str = "utf-8",
    ) -> p.ResultView[int]:
        """Atomically replace a file's contents via temp file + rename.

        Returns:
            The resulting ``p.ResultView[int]``.

        """
        payload = data.encode(encoding)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp.write(payload)
                staged = Path(tmp.name)
        except OSError as exc:
            return cast(
                "p.ResultView[int]",
                flext_core.r.fail(f"atomic write stage failed: {exc}", exception=exc),
            )
        try:
            staged.replace(path)
        except OSError as exc:
            staged.unlink(missing_ok=True)
            return cast(
                "p.ResultView[int]",
                flext_core.r.fail(f"atomic write rename failed: {exc}", exception=exc),
            )
        return cast("p.ResultView[int]", flext_core.r[int].ok(len(payload)))


__all__: list[str] = ["FlextUtilitiesFiles"]
