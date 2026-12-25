# AUTO-GENERATED FILE — Regenerate with: make check
"""Scripts package.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_core.lazy import install_lazy_exports

if TYPE_CHECKING:
    from flext_core import (
        config,
        core,
        d,
        e,
        h,
        lazy,
        lazy_namespace,
        r,
        s,
        settings,
        x,
    )
    from scripts.constants import ScriptsFlextConstants, c
    from scripts.models import ScriptsFlextModels, m
    from scripts.protocols import ScriptsFlextProtocols, p
    from scripts.typings import ScriptsFlextTypes, t
    from scripts.utilities import ScriptsFlextUtilities, u


_LAZY_IMPORTS: dict[str, str | tuple[str, str]] = {
    "ScriptsFlextConstants": ".constants",
    "ScriptsFlextModels": ".models",
    "ScriptsFlextProtocols": ".protocols",
    "ScriptsFlextTypes": ".typings",
    "ScriptsFlextUtilities": ".utilities",
    "c": ".constants",
    "config": "flext_core",
    "core": "flext_core",
    "d": "flext_core",
    "e": "flext_core",
    "h": "flext_core",
    "lazy": "flext_core",
    "lazy_namespace": "flext_core",
    "m": ".models",
    "p": ".protocols",
    "r": "flext_core",
    "s": "flext_core",
    "settings": "flext_core",
    "t": ".typings",
    "u": ".utilities",
    "x": "flext_core",
}
__all__ = (
    "ScriptsFlextConstants",
    "ScriptsFlextModels",
    "ScriptsFlextProtocols",
    "ScriptsFlextTypes",
    "ScriptsFlextUtilities",
    "c",
    "config",
    "core",
    "d",
    "e",
    "h",
    "lazy",
    "lazy_namespace",
    "m",
    "p",
    "r",
    "s",
    "settings",
    "t",
    "u",
    "x",
)

install_lazy_exports(__name__, globals(), _LAZY_IMPORTS)
