"""Lazy export typing contracts for ``lazy`` internals.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Callable, MutableMapping, Sequence
from types import ModuleType

from flext_core._typings import FlextTypingBase
from flext_core.flextlazy_instance import FlextLazyInstance


class FlextTypesLazy:
    """Typing namespace for lazy exports, including their runtime stand-ins."""

    type ModuleGlobalValue = (
        FlextTypingBase.JsonValue
        | FlextTypingBase.LazyImportMap
        | Sequence[str]
        | ModuleType
        | type
        | FlextLazyInstance
        | Callable[
            ...,
            FlextTypingBase.JsonValue | Sequence[str] | ModuleType | type | None,
        ]
        | None
    )
    type LazyExportHooks = tuple[
        Callable[[str], ModuleGlobalValue], Callable[[], list[str]]
    ]
    type ModuleGlobals = MutableMapping[
        str,
        ModuleGlobalValue | Callable[..., ModuleGlobalValue],
    ]


__all__: list[str] = ["FlextTypesLazy"]
