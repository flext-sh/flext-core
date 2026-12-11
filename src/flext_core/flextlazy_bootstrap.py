"""PEP 562 bootstrap helpers independent of generated child initializers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import importlib
import inspect
import sys
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from importlib.util import resolve_name
from types import ModuleType
from typing import TYPE_CHECKING, override

if TYPE_CHECKING:
    from types import FrameType


class FlextLazyForward(ModuleType):
    """Forward reads across a partially initialized import.

    Created only when the target module is genuinely in flight (it is in
    ``sys.modules`` with an initializing spec). Attribute reads chain names
    while it initializes and resolve to the real value once it finishes.
    Protocol use during initialization fails loud with ``ImportError``
    instead of silently serving a default. A retry that fails again
    propagates the real error: this type never hides a broken import. It is
    a ``ModuleType`` so every consumer of ``load`` keeps its declared
    contract, and it is never cached.
    """

    _OWN = frozenset({"_attrs", "_module_path"})

    def __init__(self, module_path: str, attrs: tuple[str, ...] = ()) -> None:
        """Record the target module and the attribute chain read so far.

        Args:
            module_path: Dotted path of the module still initializing.
            attrs: The chained attribute names read through this forwarder.

        """
        super().__init__(f"{module_path} (forwarding)")
        self._module_path = module_path
        self._attrs = attrs

    @staticmethod
    def module_in_flight(module_path: str) -> bool:
        """Return whether ``module_path`` is present and still initializing.

        Returns:
            ``True`` while the module executes its body in this process.

        """
        spec = getattr(sys.modules.get(module_path), "__spec__", None)
        return spec is not None and getattr(spec, "_initializing", False)

    def _resolve(self, name: str) -> object:
        """Resolve the chain plus ``name`` against the finished module.

        Returns:
            The real attribute at the end of the chain.

        Raises:
            ImportError: While the target module is still initializing.

        """
        if self.module_in_flight(self._module_path):
            msg = (
                f"module {self._module_path!r} is still initializing; "
                f"{name!r} cannot be used before its import finishes"
            )
            raise ImportError(msg)
        value: object = importlib.import_module(self._module_path)
        for attr in (*self._attrs, name):
            value = getattr(value, attr)
        return value

    @override
    def __getattr__(self, name: str) -> object:
        """Chain one more name while in flight, else resolve it.

        Returns:
            A forwarder for the extended chain, or the resolved value.

        Raises:
            AttributeError: For the forwarder's own state names.

        """
        if name in self._OWN:
            raise AttributeError(name)
        if self.module_in_flight(self._module_path):
            return FlextLazyForward(self._module_path, (*self._attrs, name))
        return self._resolve(name)

    @override
    def __bool__(self) -> bool:
        """Return the truth of the resolved value.

        Returns:
            The resolved truth value.

        """
        truth: bool = bool(self._resolve("__bool__")())  # type: ignore[operator]
        return truth

    @override
    def __len__(self) -> int:
        """Return the length of the resolved value.

        Returns:
            The resolved length.

        """
        length: int = self._resolve("__len__")()  # type: ignore[operator]
        return length

    @override
    def __iter__(self) -> object:
        """Return the iterator of the resolved value.

        Returns:
            The resolved iterator.

        """
        return self._resolve("__iter__")()  # type: ignore[operator]

    @override
    def __call__(self, *args: object, **kwargs: object) -> object:
        """Call the resolved value.

        Returns:
            The resolved call result.

        """
        return self._resolve("__call__")(*args, **kwargs)  # type: ignore[operator]

    @override
    def __getitem__(self, key: object) -> object:
        """Index the resolved value.

        Returns:
            The resolved item.

        """
        return self._resolve("__getitem__")(key)  # type: ignore[operator]

    @override
    def __contains__(self, item: object) -> bool:
        """Return whether the resolved value contains ``item``.

        Returns:
            The resolved containment answer.

        """
        contained: bool = self._resolve("__contains__")(item)  # type: ignore[operator]
        return contained

    @override
    def __eq__(self, other: object) -> bool:
        """Compare the resolved value with ``other``.

        Returns:
            The resolved equality answer.

        """
        equal: bool = self._resolve("__eq__")(other)  # type: ignore[operator]
        return equal

    @override
    def __hash__(self) -> int:
        """Return the hash of the resolved value.

        Returns:
            The resolved hash.

        """
        hashed: int = self._resolve("__hash__")()  # type: ignore[operator]
        return hashed

    @override
    def __repr__(self) -> str:
        """Return a debug representation of the pending chain.

        Returns:
            The representation.

        """
        return f"FlextLazyForward({self._module_path!r}, {self._attrs!r})"

    def __copy__(self) -> FlextLazyForward:
        """Return an independent copy of the pending chain.

        Returns:
            A forwarder with the same target and chain.

        """
        return FlextLazyForward(self._module_path, self._attrs)

    def __deepcopy__(self, memo: dict[int, object]) -> FlextLazyForward:
        """Return an independent copy of the pending chain.

        Args:
            memo: The deepcopy memo, unused because the state is immutable.

        Returns:
            A forwarder with the same target and chain.

        """
        del memo
        return FlextLazyForward(self._module_path, self._attrs)

    def __reduce__(self) -> tuple[object, tuple[str, tuple[str, ...]]]:
        """Reconstruct the forwarder through its constructor.

        Returns:
            The constructor and its arguments.

        """
        return (FlextLazyForward, (self._module_path, self._attrs))

    def __mro_entries__(self, bases: tuple[object, ...]) -> tuple[object, ...]:
        """Resolve the forwarded class when used as a base.

        Args:
            bases: The original bases of the class statement.

        Returns:
            The resolved base tuple.

        """
        resolved: object = self._resolve("__mro_entries__")(*bases)  # type: ignore[operator]
        return (resolved,)


class FlextLazyBootstrap:
    """Canonical lazy API as a container with one module cache.

    This bootstrap loader sits below the generated typing and model packages it
    installs, so it cannot import their facade: it is a behavior container, not
    a validated data contract, and stays a plain class. It reads no bytecode
    and no source: a name resolves on its first real access through ``load``,
    the single dynamic import path.
    """

    __slots__ = ("_import_module", "module_cache", "parts_imported")

    err_relative_path_requires_module: str = (
        "relative lazy-import paths require a parent module name"
    )
    entry_arity: int = 2
    """Arity of a ``(module, attribute)`` lazy-import pair."""

    def __init__(self) -> None:
        """Initialize the empty module cache and the default module importer."""
        self.module_cache: MutableMapping[str, ModuleType] = {}
        self.parts_imported: set[str] = set()
        self._import_module: Callable[[str], ModuleType] = importlib.import_module

    @property
    def cache_stats(self) -> Mapping[str, int]:
        """Expose the size of the resettable module cache."""
        return {"module_cache": len(self.module_cache)}

    @property
    def discovery_stats(self) -> Mapping[str, int]:
        """Expose the runtime counters of first-access resolution.

        ``standins`` is always zero: the runtime publishes none.
        ``parts_imported`` counts the distinct modules ``load`` imported on a
        real access. The state is kept for the life of the process, so
        ``reset`` leaves it.
        """
        return {"standins": 0, "parts_imported": len(self.parts_imported)}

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
        """Return whether this thread is still executing ``module``'s body.

        ``importlib.import_module`` waits on the per-module import lock while
        another thread initializes a module, so the only partial module it can
        hand back is one this thread is importing (a circular import). That
        state is public runtime data: a ``<module>`` code frame on the current
        stack whose globals are the module namespace.

        Returns:
            Whether this thread is still executing ``module``'s body.

        Raises:
            RuntimeError: If flext_core lazy exports require interpreter stack frames
                (inspect.currentframe() returned None; CPython is required).

        """
        frame: FrameType | None = inspect.currentframe()
        if frame is None:
            msg = (
                "flext_core lazy exports require interpreter stack frames "
                "(inspect.currentframe() returned None; CPython is required)"
            )
            raise RuntimeError(msg)
        namespace = vars(module)
        try:
            while frame is not None:
                if frame.f_code.co_name == "<module>" and frame.f_globals is namespace:
                    return True
                frame = frame.f_back
            return False
        finally:
            del frame

    def load(self, module_path: str) -> ModuleType:
        """Import ``module_path`` once and reuse it from the module cache.

        This is the lazy machinery's single dynamic-import path: lazy exports
        and data-driven discovery (module names read from published metadata)
        all load through it. A module still initializing in this thread (a
        circular import) is returned as a ``FlextLazyForward`` and never
        cached. Any other failing import propagates unchanged.

        Returns:
            The imported module.

        Raises:
            ImportError: If the import fails and no partial initialization
                cycle explains it (a cycle is forwarded instead).

        """
        cached = self.module_cache.get(module_path)
        if cached is not None:
            return cached
        try:
            mod = self._import_module(module_path)
        except ImportError:
            # Forward only a read of a module genuinely in flight; any other
            # failure propagates unchanged (fail loud, decided by live state).
            if not FlextLazyForward.module_in_flight(module_path):
                raise
            return FlextLazyForward(module_path)
        self.parts_imported.add(module_path)
        if not self._module_is_initializing(mod):
            self.module_cache[module_path] = mod
        return mod

    def _child_path(self, path: str, module_name: str | None) -> str:
        if not path.startswith("."):
            return path
        if module_name:
            return resolve_name(path, module_name)
        raise ValueError(self.err_relative_path_requires_module)

    def reset(self) -> None:
        """Reset the module cache to a clean state."""
        self.module_cache.clear()

    @staticmethod
    def build_map(
        module_groups: Mapping[str, Sequence[str]] | None = None,
        *,
        alias_groups: Mapping[str, Sequence[tuple[str, str]]] | None = None,
        sort_keys: bool = True,
    ) -> MutableMapping[str, str | tuple[str, str]]:
        """Build one flat lazy-import map.

        Returns:
            The resulting ``MutableLazyImportMap``.

        """
        out: MutableMapping[str, str | tuple[str, str]] = {
            name: module
            for module, names in (module_groups or {}).items()
            for name in names
        }
        for module, pairs in (alias_groups or {}).items():
            for name, attr in pairs:
                out[name] = (module, attr)
        return {name: out[name] for name in sorted(out)} if sort_keys else out


__all__: list[str] = ["FlextLazyBootstrap", "FlextLazyForward"]
