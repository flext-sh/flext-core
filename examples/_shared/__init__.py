# AUTO-GENERATED FILE — Regenerate with: make check
"""Examples. Shared package.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_core.lazy import install_lazy_exports

if TYPE_CHECKING:
    from examples._shared.base import ExamplesFlextSharedBase
    from examples._shared.verification import ExamplesFlextShared


_LAZY_IMPORTS: dict[str, str | tuple[str, str]] = {
    "ExamplesFlextShared": ".verification",
    "ExamplesFlextSharedBase": ".base",
}
__all__ = ("ExamplesFlextShared", "ExamplesFlextSharedBase")

install_lazy_exports(__name__, globals(), _LAZY_IMPORTS)
