"""PEP 562 bootstrap helpers independent of generated child initializers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping, MutableMapping
from importlib.util import resolve_name
from types import ModuleType


class FlextLazyBootstrap:
    """Canonical lazy API as a container with one module cache.

    This bootstrap loader sits below the generated typing and model packages it
    installs, so it cannot import their facade: it is a behavior container, not
    a validated data contract, and stays a plain class. It reads no bytecode
    and no source: a name resolves on its first real access through ``load``,
    the single dynamic import path.
    """

    __slots__ = ("_import_module", "module_cache")

    err_relative_path_requires_module: str = (
        "relative lazy-import paths require a parent module name"
    )
    entry_arity: int = 2
    """Arity of a ``(module, attribute)`` lazy-import pair."""

    def __init__(self) -> None:
        """Initialize the empty module cache and the default module importer."""
        self.module_cache: MutableMapping[str, ModuleType] = {}

        self._import_module: Callable[[str], ModuleType] = importlib.import_module

    def _norm_entry(
        self,
        module_path: str,
        name: str,
        entry: str | tuple[str, str],
    ) -> str | tuple[str, str]:
        """Return one lazy-import entry with its module path made absolute.

        Returns:
            The absolute module path, or the ``(module, attribute)`` pair.

        Raises:
            TypeError: If the entry is neither a module path nor a pair of paths.

        """
        if isinstance(entry, str) and isinstance(name, str):
            return self._child_path(entry, module_path)
        if (
            isinstance(entry, tuple)
            and len(entry) == self.entry_arity
            and isinstance(name, str)
        ):
            target, attr = entry
            if isinstance(target, str) and isinstance(attr, str):
                return (self._child_path(target, module_path), attr)
        msg = f"lazy import {name!r} must be a module path or (module, attribute)"
        raise TypeError(msg)

    def normalize_map(
        self,
        module_path: str,
        raw: Mapping[str, str | tuple[str, str]] | None,
    ) -> MutableMapping[str, str | tuple[str, str]]:
        """Return normalized lazy-import entries for runtime metadata readers.

        Returns:
            Normalized lazy-import entries for runtime metadata readers.

        Raises:
            TypeError: If ``raw`` is not a mapping of names to import entries.

        """
        if raw is None:
            return {}
        if not isinstance(raw, Mapping):
            msg = "lazy imports must be a mapping of names to import entries"
            raise TypeError(msg)
        return {
            name: self._norm_entry(module_path, name, entry)
            for name, entry in raw.items()
        }

    @staticmethod
    def _module_is_initializing(module: ModuleType) -> bool:
        """A partially initialized owner must never populate the export cache.

        Returns:
            Whether the import machinery is still executing the module.

        """
        return bool(getattr(module.__spec__, "_initializing", False))

    def load(self, module_path: str) -> ModuleType:
        """Cache only completely initialized owners.

        Returns:
            The imported module, cached after initialization finishes.

        """
        cached = self.module_cache.get(module_path)
        if cached is not None:
            return cached
        module = self._import_module(module_path)
        if not self._module_is_initializing(module):
            self.module_cache[module_path] = module
        return module

    def _child_path(self, path: str, module_name: str | None) -> str:
        if not path.startswith("."):
            return path
        if module_name:
            return resolve_name(path, module_name)
        raise ValueError(self.err_relative_path_requires_module)


__all__: list[str] = ["FlextLazyBootstrap"]
