"""PEP 562 lazy export helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from types import ModuleType
from typing import TYPE_CHECKING

from flext_core.flextlazy_bootstrap import FlextLazyBootstrap

if TYPE_CHECKING:
    from flext_core import t


class FlextLazyExports(FlextLazyBootstrap):
    """Install and resolve exports without generated-package bootstrap imports.

    A package installs a pure export map (name to module); nothing is read,
    scanned or imported at install time. A name resolves on its first access
    by importing its module and reading the real attribute.
    """

    def get(
        self,
        name: str,
        lazy_imports: Mapping[str, str | tuple[str, str]],
        module_globals: t.ModuleGlobals,
        module_name: str,
    ) -> t.ModuleGlobalValue:
        """Resolve a declared export and cache only the completed value.

        Returns:
            The value exported by the declared module.

        Raises:
            AttributeError: If the export or its target attribute is absent.
            ImportError: If loading the owner fails during attribute resolution.

        """
        declared = lazy_imports.get(name)
        if declared is None:
            msg = f"module {module_name!r} has no attribute {name!r}"
            raise AttributeError(msg)
        entry = self._norm_entry(module_name, name, declared)
        path, attribute = (entry, name) if isinstance(entry, str) else entry
        try:
            module = self.load(path)
        except AttributeError as exc:
            msg = f"lazy import of {path!r} for {name!r} in {module_name!r} failed"
            raise ImportError(msg, name=path) from exc
        self._cleanup_child(module_name, path, lazy_imports)
        value: t.ModuleGlobalValue = getattr(module, attribute) if attribute else module
        if not self._module_is_initializing(module):
            module_globals[name] = value
        return value

    @staticmethod
    def cleanup(
        module_name: str,
        lazy_imports: Mapping[str, str | tuple[str, str]],
    ) -> None:
        """Remove eager child module attrs."""
        current = sys.modules.get(module_name)
        if current is None:
            return
        mod_dict, seen, prefix = vars(current), set[str](), f"{module_name}."
        for entry in lazy_imports.values():
            path = entry if isinstance(entry, str) else entry[0]
            if path.startswith("."):
                path = f"{module_name}{path}"
            if not path.startswith(prefix):
                continue
            sub = path[len(prefix) :].partition(".")[0]
            if sub and sub not in seen and isinstance(mod_dict.get(sub), ModuleType):
                declared = lazy_imports.get(sub)
                # Only an explicit module export ((path, "")) is served by the
                # submodule binding itself; every other entry serves an
                # attribute, so the binding would shadow the declared value.
                exports_module = isinstance(declared, tuple) and not declared[1]
                if not exports_module:
                    seen.add(sub)
                    mod_dict.pop(sub, None)

    @staticmethod
    def _cleanup_child(
        module_name: str,
        module_path: str,
        lazy_imports: Mapping[str, str | tuple[str, str]],
    ) -> None:
        """Remove the one child binding the just-finished import added.

        The full cleanup scans every declared entry; on a resolution only the
        first segment of the loaded module can have been bound, so the hot
        path inspects exactly that child.
        """
        prefix = f"{module_name}."
        if not module_path.startswith(prefix):
            return
        current = sys.modules.get(module_name)
        if current is None:
            return
        sub = module_path[len(prefix) :].partition(".")[0]
        mod_dict = vars(current)
        if not sub or not isinstance(mod_dict.get(sub), ModuleType):
            return
        declared = lazy_imports.get(sub)
        # Only an explicit module export ((path, "")) is served by the
        # submodule binding itself; every other entry serves an attribute.
        if not (isinstance(declared, tuple) and not declared[1]):
            mod_dict.pop(sub, None)

    def install(
        self,
        module_name: str,
        module_globals: t.ModuleGlobals,
        lazy_imports: Mapping[str, str | tuple[str, str]],
        *,
        public_exports: Sequence[str] | None = None,
    ) -> t.LazyExportHooks:
        """Install __getattr__/__dir__/__all__ over the init's own literal map.

        The package declares ``_LAZY_IMPORTS`` itself, as a literal dict, and
        passes it here; this installer never publishes a map of its own.

        Installing is pure: it normalizes the export map and binds the hooks.
        It reads and imports nothing; every export, class or module, resolves
        on its first access through ``get``.

        The published ``__all__``/``__dir__`` surface is ``public_exports``
        when given, else the package's own literal ``__all__`` (which may
        name eager helpers outside the map), else the map's keys.

        Returns:
            The installed PEP 562 hooks.

        """
        normalized = self.normalize_map(module_name, lazy_imports)
        for name in normalized:
            module_globals.pop(name, None)
        declared = module_globals.get("__all__")
        if public_exports is not None:
            names = tuple(dict.fromkeys(public_exports))
        elif isinstance(declared, (tuple, list)):
            names = tuple(dict.fromkeys(str(name) for name in declared))
        else:
            names = tuple(normalized)

        def _module_getattr(name: str) -> t.ModuleGlobalValue:
            return self.get(name, normalized, module_globals, module_name)

        def _module_dir() -> list[str]:
            return list(names)

        module_globals["__getattr__"] = _module_getattr
        # Synthetic consumer namespaces (plain dicts that never enter
        # sys.modules) install the dict-level ``__getattr__`` above; the
        # module-object publication only applies to registered modules.
        target = sys.modules.get(module_name)
        if target is not None:
            vars(target)["__getattr__"] = _module_getattr
        module_globals["__dir__"] = _module_dir
        module_globals["__all__"] = names

        self.cleanup(module_name, normalized)
        return (_module_getattr, _module_dir)


__all__: list[str] = ["FlextLazyExports"]
