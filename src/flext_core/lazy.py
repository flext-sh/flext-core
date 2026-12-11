"""PEP 562 lazy export helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence
from typing import Any

from flext_core.flextlazy_exports import FlextLazyExports


def install_lazy_exports(
    module_name: str,
    module_globals: MutableMapping[str, Any],
    lazy_imports: Mapping[str, str | tuple[str, str]],
    *,
    public_exports: Sequence[str] | None = None,
    deferred_members: object = None,
) -> tuple[Any, Any]:
    """Install a pure export map (name to module); reads and imports nothing.

    ``deferred_members`` belongs to the exterminated stand-in design: it is
    accepted and ignored while the fleet's generated initializers move to the
    pure map (ADR-028 Decision 7 deprecated-signature window), and publishes
    no stand-in.

    Returns:
        The installed PEP 562 hooks.

    """
    del deferred_members
    return lazy.install(
        module_name,
        module_globals,
        lazy_imports,
        public_exports=public_exports,
    )


lazy = FlextLazyExports()
"""Shared lazy owner used by package-level exports: the single runtime owner."""
build_lazy_import_map = lazy.build_map
"""Convenience alias for building flat lazy import maps."""
lazy_getattr = lazy.get
"""Resolve a requested package export through its declared lazy import map."""


def resolve_lazy_members(target: type) -> tuple[str, ...]:
    """Return the deferred member names along ``target``'s MRO (always empty now).

    Returns:
        The empty tuple.

    """
    del target
    return ()

LAZY_STATE: dict[str, object] = {}
"""Empty lazy state: nothing is cached across installs."""


def lazy_invalidate(module_name: str) -> None:
    """Accept a module name and invalidate nothing (no caches exist)."""
    del module_name


__all__ = (
    "LAZY_STATE",
    "build_lazy_import_map",
    "install_lazy_exports",
    "lazy",
    "lazy_getattr",
    "lazy_invalidate",
    "resolve_lazy_members",
)
