"""PEP 562 lazy export helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from types import ModuleType
from typing import TYPE_CHECKING, cast

from flext_core.flextlazy_bootstrap import FlextLazyBootstrap, FlextLazyForward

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
        """Resolve one lazy symbol and cache it.

        Returns:
            The resulting ``t.ModuleGlobalValue``.

        Raises:
            AttributeError: If module.
            ImportError: If lazy import of.

        """
        declared = lazy_imports.get(name)
        if declared is None:
            msg = f"module {module_name!r} has no attribute {name!r}"
            raise AttributeError(msg)
        entry = self._norm_entry(module_name, name, declared)
        module_path, attr = (entry, name) if isinstance(entry, str) else entry

        try:
            mod = self.load(module_path)
        except AttributeError as exc:
            # CPython's from-import swallows an AttributeError escaping a module
            # __getattr__ together with its cause; a target module that fails
            # to execute is a defect, never a missing name, so it fails loud.
            msg = (
                f"lazy import of {module_path!r} for {name!r} in {module_name!r} failed"
            )
            raise ImportError(msg, name=module_path) from exc
        self.cleanup(module_name, lazy_imports)
        forwarding = isinstance(mod, FlextLazyForward)
        if not attr:
            if not forwarding and not self._module_is_initializing(mod):
                module_globals[name] = mod
            return mod

        try:
            value: t.ModuleGlobalValue = getattr(mod, attr)
        except AttributeError as exc:
            if isinstance(entry, str) and module_path.rsplit(".", 1)[-1] == name:
                if not forwarding and not self._module_is_initializing(mod):
                    module_globals[name] = mod
                return mod
            if forwarding or self._module_is_initializing(mod):
                # A circular read: forward it to the finished module.
                return cast(
                    "t.ModuleGlobalValue",
                    FlextLazyForward(module_path, (attr,)),
                )
            msg = f"module {module_path!r} has no attribute {attr!r}"
            raise AttributeError(msg) from exc

        # A forwarder is never cached: the finished module serves the value.
        if not forwarding and not self._module_is_initializing(mod):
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
                declared_path = (
                    (declared if isinstance(declared, str) else declared[0])
                    if declared is not None
                    else None
                )
                if declared_path is not None and declared_path.startswith("."):
                    declared_path = f"{module_name}{declared_path}"
                if declared_path != f"{prefix}{sub}":
                    seen.add(sub)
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

        Returns:
            The installed PEP 562 hooks.

        """
        normalized = self.normalize_map(module_name, lazy_imports)
        for name in normalized:
            module_globals.pop(name, None)
        if public_exports is not None:
            names = tuple(dict.fromkeys(public_exports))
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
