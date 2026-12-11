"""PEP 562 bootstrap helpers independent of generated child initializers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import dis
import importlib
import inspect
import sys
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from importlib.abc import InspectLoader
from importlib.machinery import PathFinder
from importlib.util import resolve_name
from types import CodeType, ModuleType
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from types import FrameType

    from flext_core import t


class FlextLazyBootstrap:
    """Canonical lazy API as a container with runtime reuse caches.

    This bootstrap loader sits below the generated typing and model packages it
    installs, so it cannot import their facade: it is a behavior container, not
    a validated data contract, and stays a plain class exactly like its
    ``FlextLazyMember``/``FlextLazyAttribute`` siblings.
    """

    __slots__ = (
        "_import_module",
        "child_lazy_cache",
        "child_merge_cache",
        "class_cache",
        "code_cache",
        "import_cache",
        "install_cache",
        "module_cache",
        "normalized_map_cache",
        "standins",
    )

    generic_scope_prefix: str = "<generic parameters of "
    """Name prefix of the code that holds a PEP 695 class statement."""

    err_relative_path_requires_module: str = (
        "relative lazy-import paths require a parent module name"
    )

    def __init__(self) -> None:
        """Initialize the empty reuse caches and the default module importer."""
        self.module_cache: MutableMapping[str, ModuleType] = {}
        self.child_lazy_cache: MutableMapping[
            str, MutableMapping[str, str | tuple[str, str]]
        ] = {}
        self.child_merge_cache: MutableMapping[
            tuple[str, ...],
            MutableMapping[str, str | tuple[str, str]],
        ] = {}
        # The entry keeps its source map alive: an ``id()`` key alone is reused
        # once a transient map is freed, and would serve another map's
        # normalization.
        self.normalized_map_cache: MutableMapping[
            tuple[str, int],
            tuple[
                Mapping[str, str | tuple[str, str]] | None,
                MutableMapping[str, str | tuple[str, str]],
            ],
        ] = {}
        self.install_cache: MutableMapping[
            str, tuple[tuple[int, int, int, int], t.LazyExportHooks]
        ] = {}
        # Compiled code, classes and imports read for stand-ins, and every
        # stand-in built by ``(module, qualname)``: run time only, in memory,
        # reused and grown by each discovery, never discarded.
        self.code_cache: MutableMapping[str, CodeType] = {}
        self.class_cache: MutableMapping[
            str, Mapping[str, tuple[CodeType, CodeType]]
        ] = {}
        self.import_cache: MutableMapping[str, Mapping[str, tuple[str, str]]] = {}
        self.standins: MutableMapping[tuple[str, str], type] = {}
        self._import_module: Callable[[str], ModuleType] = importlib.import_module

    @property
    def cache_stats(self) -> Mapping[str, int]:
        """Expose the sizes of the resettable export caches."""
        return {"module_cache": len(self.module_cache)}

    @property
    def discovery_stats(self) -> Mapping[str, int]:
        """Expose the sizes of the stand-in discovery state.

        These count the modules whose code was read without importing them
        (``code_cache``), the modules whose class statements were decoded
        (``class_cache``), the modules whose import bindings were decoded
        (``import_cache``) and the stand-in classes built (``standins``). The
        state is kept for the life of the process, so ``reset`` leaves it.
        """
        return {
            "code_cache": len(self.code_cache),
            "class_cache": len(self.class_cache),
            "import_cache": len(self.import_cache),
            "standins": len(self.standins),
        }

    @staticmethod
    def _norm_cache_key(
        module_path: str,
        raw: Mapping[str, str | tuple[str, str]] | None,
    ) -> tuple[str, int]:
        return (module_path, id(raw))

    def _norm_map(
        self,
        module_path: str,
        raw: Mapping[str, str | tuple[str, str]] | None,
    ) -> MutableMapping[str, str | tuple[str, str]]:
        cache_key = self._norm_cache_key(module_path, raw)
        cached = self.normalized_map_cache.get(cache_key)
        if cached is not None and cached[0] is raw:
            return cached[1]

        # The entry shape is validated here, stdlib-only: the runtime never
        # imports a third-party validator.
        if not isinstance(raw, Mapping):
            msg = f"lazy imports must be a mapping, not {raw!r}"
            raise TypeError(msg)
        out: MutableMapping[str, str | tuple[str, str]] = {}
        for name, entry in raw.items():
            if not isinstance(name, str):
                msg = f"lazy import name must be a string, not {name!r}"
                raise TypeError(msg)
            if isinstance(entry, str):
                out[name] = self._child_path(entry, module_path)
                continue
            if not (
                isinstance(entry, (tuple, list))
                and len(entry) == 2
                and all(isinstance(part, str) for part in entry)
            ):
                msg = (
                    f"lazy import {name!r} must be a module path or "
                    f"(module, attribute), not {entry!r}"
                )
                raise TypeError(msg)
            target, attr = entry
            resolved = self._child_path(target, module_path)
            out[name] = (resolved, attr)

        self.normalized_map_cache[cache_key] = (raw, out)
        return out

    def normalize_map(
        self,
        module_path: str,
        raw: Mapping[str, str | tuple[str, str]] | None,
    ) -> MutableMapping[str, str | tuple[str, str]]:
        """Return normalized lazy-import entries for runtime metadata readers.

        Returns:
            Normalized lazy-import entries for runtime metadata readers.

        """
        return self._norm_map(module_path, raw)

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

        This is the lazy machinery's single dynamic-import path: lazy exports,
        lazy members and data-driven discovery (module names read from
        published metadata) all load through it. A module still initializing
        in this thread (a circular import) is returned but never cached.

        Returns:
            The imported module.

        """
        cached = self.module_cache.get(module_path)
        if cached is not None:
            return cached
        try:
            mod = self._import_module(module_path)
        except ImportError:
            if not self._partial_import_in_progress(module_path):
                raise
            # A cycle through a module still executing its body: return a
            # forwarding module so the read resolves once the import finishes.
            proxy = ModuleType(f"{module_path} (deferred)")

            def __getattr__(name: str) -> object:
                return getattr(importlib.import_module(module_path), name)

            vars(proxy)["__getattr__"] = __getattr__
            return proxy
        if not self._module_is_initializing(mod):
            self.module_cache[module_path] = mod
        return mod

    @staticmethod
    def _partial_import_in_progress(module_path: str) -> bool:
        """Return whether ``module_path`` is partially initialized right now.

        A failing import of a module still executing its body is a
        partial-initialization cycle, not a missing dependency: the module
        will bind the name later. A module absent from ``sys.modules`` is
        never a cycle and keeps its own error.
        """
        spec = getattr(sys.modules.get(module_path), "__spec__", None)
        return bool(spec is not None and getattr(spec, "_initializing", False))

    def _module_code(self, module_path: str) -> CodeType:
        """Return the compiled code of ``module_path`` without importing it.

        The code is read once per process by the standard path-based finder's
        own loader, so an import hook (assertion rewriting, a type-checking
        claw) neither hides nor alters it, and is kept in memory for every
        later stand-in of the same module.

        Returns:
            The module's code object.

        Raises:
            ModuleNotFoundError: If ``module_path`` does not exist.
            ImportError: If its loader exposes no code to read.

        """
        cached = self.code_cache.get(module_path)
        if cached is not None:
            return cached
        parent = module_path.rpartition(".")[0]
        spec = PathFinder.find_spec(
            module_path, self.load(parent).__path__ if parent else None
        )
        if spec is None:
            msg = f"no module named {module_path!r}"
            raise ModuleNotFoundError(msg, name=module_path)
        loader = spec.loader
        code = (
            loader.get_code(module_path) if isinstance(loader, InspectLoader) else None
        )
        if code is None:
            msg = f"module {module_path!r} exposes no code to read"
            raise ImportError(msg, name=module_path)
        self.code_cache[module_path] = code
        return code

    def _module_classes(
        self, module_path: str
    ) -> Mapping[str, tuple[CodeType, CodeType]]:
        """Return every class of ``module_path``: its body and its statement scope.

        Class statements live in a module, a class body or the type-parameter
        scope of a PEP 695 class, never in a function, so only those code
        objects are walked and nothing is decoded. The result is kept in
        memory for every later stand-in of the module.

        Returns:
            ``{qualname: (body, scope holding its statement)}``.

        """
        cached = self.class_cache.get(module_path)
        if cached is not None:
            return cached
        classes: dict[str, tuple[CodeType, CodeType]] = {}
        pending = [self._module_code(module_path)]
        while pending:
            scope = pending.pop()
            for const in scope.co_consts:
                if not isinstance(const, CodeType):
                    continue
                if not const.co_flags & inspect.CO_OPTIMIZED:
                    classes[const.co_qualname] = (const, scope)
                    pending.append(const)
                elif const.co_name.startswith(self.generic_scope_prefix):
                    pending.append(const)
        self.class_cache[module_path] = classes
        return classes

    def _class_statement(
        self, module_path: str, qualname: str
    ) -> tuple[CodeType, CodeType]:
        """Return the class body of ``qualname`` and the scope of its statement.

        Returns:
            ``(body, scope)``.

        Raises:
            AttributeError: If the code declares no class ``qualname``.

        """
        found = self._module_classes(module_path).get(qualname)
        if found is None:
            msg = f"module {module_path!r} declares no class {qualname!r}"
            raise AttributeError(msg, name=qualname)
        return found

    def _class_bases(
        self, module_path: str, qualname: str
    ) -> tuple[tuple[str, ...], ...]:
        """Return each base of a plain class statement as a dotted path.

        Only the statement is decoded: the units that follow the body
        constant, up to the call that builds the class.

        Returns:
            One tuple of names per base, in base order (``Outer.Inner`` is
            ``("Outer", "Inner")``).

        Raises:
            TypeError: If a base is not a dotted name or the statement passes
                keywords (a metaclass), which no stand-in represents.

        """
        body, scope = self._class_statement(module_path, qualname)
        op = dis.opmap
        units = self._units(scope)
        index = next(
            position
            for position, (opcode, argument) in enumerate(units)
            if opcode == op["LOAD_CONST"] and scope.co_consts[argument] is body
        )
        packing = {op["BUILD_LIST"], op["LIST_APPEND"], op["CALL_INTRINSIC_1"]}
        bases: list[tuple[str, ...] | None] = []
        # A subscripted base (``s[bool]``) loads its index after the name; the
        # index is a placeholder that ``BINARY_SUBSCR`` drops again.
        # MAKE_FUNCTION, then the class name, then one load chain per base;
        # a long base list is packed into a list and called with ``*args``.
        # A PEP 695 statement adds the closure attribute and the implicit
        # ``Generic`` base (``.type_params``, ``.generic_base``), which is no
        # base to follow.
        generic = scope.co_name.startswith(self.generic_scope_prefix)
        skipped = packing | {op["STORE_FAST"]}
        for opcode, argument in units[index + (4 if generic else 3) :]:
            if opcode in {op["CALL"], op["CALL_FUNCTION_EX"]}:
                if None in bases:
                    break
                return tuple(base for base in bases if base is not None)
            if generic and self._generic_index(scope, bases, opcode, argument):
                continue
            if opcode in (skipped if generic else packing):
                continue
            if self._subscript_index(bases, opcode, argument):
                continue
            if opcode in {op["LOAD_NAME"], op["LOAD_FROM_DICT_OR_GLOBALS"]}:
                bases.append(
                    self._class_base_name(
                        module_path,
                        qualname,
                        scope.co_names[argument],
                        classdict_lookup=opcode == op["LOAD_FROM_DICT_OR_GLOBALS"],
                    ),
                )
            elif generic and opcode == op["LOAD_GLOBAL"] and not argument & 1:
                # The generic scope is a function: a base is a global load,
                # whose lowest bit is the push-null flag.
                bases.append((scope.co_names[argument >> 1],))
            elif (
                opcode == op["LOAD_ATTR"]
                and not argument & 1
                and bases
                and bases[-1] is not None
            ):
                # ``LOAD_ATTR`` keeps a method-load flag in its lowest bit.
                bases[-1] = (*(bases[-1] or ()), scope.co_names[argument >> 1])
            else:
                break
        msg = (
            f"class {module_path}.{qualname} has a base or keyword that is not "
            "a dotted name; no stand-in represents it"
        )
        raise TypeError(msg)

    @staticmethod
    def _generic_index(
        scope: CodeType,
        bases: list[tuple[str, ...] | None],
        opcode: int,
        argument: int,
    ) -> bool:
        """Preserve type-parameter loads while omitting compiler bookkeeping.

        Returns:
            Whether the instruction loads a local or captured generic value.

        """
        op = dis.opmap
        loaded: tuple[str, ...]
        if opcode in {op["LOAD_DEREF"], op["LOAD_FROM_DICT_OR_DEREF"]}:
            names = (
                *scope.co_varnames,
                *(name for name in scope.co_cellvars if name not in scope.co_varnames),
                *scope.co_freevars,
            )
            loaded = (names[argument],)
        elif opcode == op["LOAD_FAST"]:
            loaded = (scope.co_varnames[argument],)
        elif opcode in {op["LOAD_FAST_LOAD_FAST"], op["STORE_FAST_LOAD_FAST"]}:
            indices = (
                (argument >> 4, argument & 15)
                if opcode == op["LOAD_FAST_LOAD_FAST"]
                else (argument & 15,)
            )
            loaded = tuple(scope.co_varnames[index] for index in indices)
        else:
            return False
        bases.extend(
            None
            for name in loaded
            if not name.startswith(".") and name != "__classdict__"
        )
        return True

    def _class_base_name(
        self,
        module_path: str,
        qualname: str,
        name: str,
        *,
        classdict_lookup: bool,
    ) -> tuple[str, ...] | None:
        """Return a name path while keeping class-dictionary bindings opaque.

        Class scopes with jumps or exception handlers are not decodable. In a
        straight-line scope, bindings are read only up to the nested declaration.

        Returns:
            The decoded name path, or an opaque value when it cannot be resolved.

        """
        if not classdict_lookup:
            return (name,)
        parent = qualname.rpartition(".")[0]
        body, _ = self._class_statement(module_path, parent)
        units = self._units(body)
        if body.co_exceptiontable or any(opcode in dis.hasjump for opcode, _ in units):
            return None
        _, declaration = self._class_statement(module_path, qualname)
        op = dis.opmap
        bound = False
        for opcode, argument in units:
            if opcode == op["LOAD_CONST"] and body.co_consts[argument] is declaration:
                return None if bound else (name,)
            if (
                opcode in {op["STORE_NAME"], op["DELETE_NAME"]}
                and body.co_names[argument] == name
            ):
                bound = opcode == op["STORE_NAME"]
        return None

    @staticmethod
    def _subscript_index(
        bases: list[tuple[str, ...] | None], opcode: int, argument: int
    ) -> bool:
        """Apply a subscript-index unit of a base to ``bases``.

        A constant or tuple of an index becomes a placeholder and the
        subscript drops it, leaving the subscripted name as the base.

        Returns:
            Whether the unit was a subscript-index unit.

        """
        op = dis.opmap
        if opcode == op["LOAD_CONST"] and bases:
            bases.append(None)
        elif opcode == op["BUILD_TUPLE"] and len(bases) >= argument:
            del bases[len(bases) - argument :]
            bases.append(None)
        elif opcode == op["BINARY_SUBSCR"] and len(bases) > 1:
            bases.pop()
        else:
            return False
        return True

    def _class_members(self, module_path: str, qualname: str) -> tuple[str, ...]:
        """Return the names the class body stores, mangled as the class stores them.

        Returns:
            The non-dunder member names in binding order.

        """
        body, _ = self._class_statement(module_path, qualname)
        store, extend = dis.opmap["STORE_NAME"], dis.opmap["EXTENDED_ARG"]
        delete = dis.opmap["DELETE_NAME"]
        raw, names, stored, prefix = body.co_code, body.co_names, dict[str, None](), 0
        # Inline ``CACHE`` units never carry ``STORE_NAME``; ``EXTENDED_ARG``
        # prefixes fold into the argument.
        for index in range(0, len(raw), 2):
            opcode, argument = raw[index], prefix | raw[index + 1]
            prefix = argument << 8 if opcode == extend else 0
            if opcode == store:
                stored[names[argument]] = None
            elif opcode == delete:
                stored.pop(names[argument], None)
        return tuple(
            name
            for name in stored
            if not (name.startswith("__") and name.endswith("__"))
        )

    def _import_route(self, module_path: str, name: str) -> tuple[str, str] | None:
        """Return the ``(module, attribute)`` a ``from`` import binds to ``name``.

        The module's ``from`` imports are decoded once and kept in memory.

        Returns:
            The absolute source module and imported attribute, or ``None``
            when the module binds ``name`` by no ``from`` import.

        """
        routes = self.import_cache.get(module_path)
        if routes is None:
            routes = {}
            code = self._module_code(module_path)
            units = self._units(code)
            package = module_path.rpartition(".")[0]
            op = dis.opmap
            for index, (opcode, argument) in enumerate(units):
                if opcode != op["IMPORT_NAME"]:
                    continue
                level = code.co_consts[units[index - 2][1]]
                source = code.co_names[argument]
                absolute = (
                    resolve_name("." * level + source, package)
                    if isinstance(level, int) and level
                    else source
                )
                for (imported, origin), (stored, alias) in zip(
                    units[index + 1 :: 2], units[index + 2 :: 2], strict=False
                ):
                    if imported != op["IMPORT_FROM"] or stored != op["STORE_NAME"]:
                        break
                    routes[code.co_names[alias]] = (absolute, code.co_names[origin])
            self.import_cache[module_path] = routes
        return routes.get(name)

    @staticmethod
    def _units(code: CodeType) -> Sequence[tuple[int, int]]:
        """Return ``code``'s instructions as ``(opcode, argument)`` pairs.

        The wordcode is read directly, two bytes per unit: ``EXTENDED_ARG``
        prefixes fold into the argument and inline ``CACHE`` units are
        skipped. ``dis.get_instructions`` builds an object per instruction
        and measured 65 times slower over the 660 parts of flext-infra and
        flext-cli (377 ms against 5.7 ms). Only statement scopes and module
        code are decoded, never class bodies.

        Returns:
            The decoded instructions in order.

        """
        extend, cache = dis.opmap["EXTENDED_ARG"], dis.opmap["CACHE"]
        raw, units, prefix = code.co_code, list[tuple[int, int]](), 0
        for index in range(0, len(raw), 2):
            opcode, argument = raw[index], prefix | raw[index + 1]
            prefix = argument << 8 if opcode == extend else 0
            if opcode not in {extend, cache}:
                units.append((opcode, argument))
        return units

    def _child_map(
        self, module_path: str
    ) -> MutableMapping[str, str | tuple[str, str]]:
        cached = self.child_lazy_cache.get(module_path)
        if cached is not None:
            return cached
        child = self.load(module_path)
        raw_lazy_imports = vars(child).get("_LAZY_IMPORTS")
        if raw_lazy_imports is None:
            normalized: MutableMapping[str, str | tuple[str, str]] = {}
            self.child_lazy_cache[module_path] = normalized
            return normalized
        normalized = self._norm_map(child.__name__, raw_lazy_imports)
        self.child_lazy_cache[module_path] = normalized
        return normalized

    def _child_path(self, path: str, module_name: str | None) -> str:
        if not path.startswith("."):
            return path
        if module_name:
            return resolve_name(path, module_name)
        raise ValueError(self.err_relative_path_requires_module)

    def reset(self) -> None:
        """Reset all lazy caches to a clean state."""
        self.module_cache.clear()
        self.child_lazy_cache.clear()
        self.child_merge_cache.clear()
        self.normalized_map_cache.clear()
        self.install_cache.clear()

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


__all__: list[str] = ["FlextLazyBootstrap"]
