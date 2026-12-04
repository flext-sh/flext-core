# AUTO-GENERATED FILE — Regenerate with: make check
"""Examples package.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_core.lazy import install_lazy_exports

if TYPE_CHECKING:
    from examples.constants import ExamplesFlextConstants, c
    from examples.ex_05_flext_mixins import ExamplesFlextMixins
    from examples.ex_06_flext_context import ExamplesFlextContext
    from examples.models import ExamplesFlextModels, m
    from examples.protocols import ExamplesFlextProtocols, p
    from examples.shared import ExamplesFlextShared
    from examples.typings import t
    from examples.utilities import u
    from flext_core import (
        config,
        core,
        d,
        e,
        h,
        lazy_bind,
        lazy_lookup,
        r,
        s,
        settings,
        x,
    )


__all__: tuple[str, ...] = (
    "ExamplesFlextConstants",
    "ExamplesFlextContext",
    "ExamplesFlextMixins",
    "ExamplesFlextModels",
    "ExamplesFlextProtocols",
    "ExamplesFlextShared",
    "c",
    "config",
    "core",
    "d",
    "e",
    "h",
    "lazy_bind",
    "lazy_lookup",
    "m",
    "p",
    "r",
    "s",
    "settings",
    "t",
    "u",
    "x",
)

install_lazy_exports(
    __name__,
    globals(),
    {
        "ExamplesFlextConstants": ".constants",
        "ExamplesFlextContext": ".ex_06_flext_context",
        "ExamplesFlextMixins": ".ex_05_flext_mixins",
        "ExamplesFlextModels": ".models",
        "ExamplesFlextProtocols": ".protocols",
        "ExamplesFlextShared": ".shared",
        "c": ".constants",
        "config": "flext_core",
        "core": "flext_core",
        "d": "flext_core",
        "e": "flext_core",
        "h": "flext_core",
        "lazy_bind": "flext_core",
        "lazy_lookup": "flext_core",
        "m": ".models",
        "p": ".protocols",
        "r": "flext_core",
        "s": "flext_core",
        "settings": "flext_core",
        "t": ".typings",
        "u": ".utilities",
        "x": "flext_core",
    },
    public_exports=__all__,
)
