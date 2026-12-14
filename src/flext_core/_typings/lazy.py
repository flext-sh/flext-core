"""Lazy export typing contracts for ``lazy`` internals.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Callable, MutableMapping, Sequence
from types import ModuleType

from flext_core import _typings


class FlextTypesLazy:
    """Typing namespace for lazy exports."""

    type ModuleGlobalValue = (
        _typings.FlextTypingBase.JsonValue
        | _typings.FlextTypingBase.LazyImportMap
        | Sequence[str]
        | ModuleType
        | type
        | Callable[
            ...,
            _typings.FlextTypingBase.JsonValue
            | Sequence[str]
            | ModuleType
            | type
            | None,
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
