"""Lazy export installation — stdlib-only, no stand-ins or pre-discovery.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Mapping, MutableMapping
from typing import Any


class FlextUtilitiesLazy:
    """Install PEP 562 lazy exports into a module — stdlib only.

    ``import pkg`` loads nothing.  The first real attribute access imports
    the owner module and caches the value.  No stand-ins, no pre-discovery,
    no deferred members.
    """

    @staticmethod
    def install_lazy_exports(
        module_name: str,
        module_globals: MutableMapping[str, Any],
        lazy_imports: Mapping[str, str | tuple[str, str]],
        *,
        public_exports: object = None,
        deferred_members: object = None,
        **_kwargs: object,
    ) -> tuple[Any, Any]:
        """Install ``__getattr__``/``__dir__`` so names resolve on first access.

        Args:
            module_name: Fully qualified module name.
            module_globals: The module's ``globals()`` dict.
            lazy_imports: Mapping of export name to module path (str) or
                (module_path, attr_name) tuple.

        """
        normalized: dict[str, str | tuple[str, str]] = dict(lazy_imports)
        module_globals["_LAZY_IMPORTS"] = normalized

        # Remove any stale module-level binding (e.g. submodule imported
        # by Python's import system) so the lazy resolver owns the name.
        for name in normalized:
            module_globals.pop(name, None)

        def _load(name: str) -> Any:
            entry = normalized[name]
            if isinstance(entry, str):
                module_path, attr = entry, name
            else:
                module_path, attr = entry
            try:
                if module_path.startswith("."):
                    mod = importlib.import_module(module_path, package=module_name)
                else:
                    mod = importlib.import_module(module_path)
            except ModuleNotFoundError:
                raise
            except Exception as exc:
                raise ImportError(f"lazy import of {module_path!r} failed") from exc
            try:
                value = getattr(mod, attr)
            except AttributeError:
                raise AttributeError(attr) from None
            module_globals[name] = value
            return value

        def __getattr__(name: str) -> Any:
            if name in normalized:
                return _load(name)
            raise AttributeError(
                f"module {module_name!r} has no attribute {name!r}"
            )

        def __dir__() -> list[str]:
            return list(normalized)

        module_globals["__getattr__"] = __getattr__
        module_globals["__dir__"] = __dir__
        target = sys.modules.get(module_name)
        if target is not None:
            vars(target)["__getattr__"] = __getattr__
            vars(target)["__dir__"] = __dir__
        return (__getattr__, __dir__)


install_lazy_exports = FlextUtilitiesLazy.install_lazy_exports
"""Stdlib-only installer for PEP 562 lazy exports."""

__all__: list[str] = ["FlextUtilitiesLazy", "install_lazy_exports"]
"""Public exports of the lazy utilities module."""