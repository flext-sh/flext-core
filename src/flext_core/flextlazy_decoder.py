"""Class statements read from compiled code, without importing their module.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import dis
import inspect
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from importlib.abc import InspectLoader
from importlib.machinery import PathFinder
from importlib.util import resolve_name
from itertools import pairwise
from types import CodeType

from flext_core.flextlazy_exports import FlextLazyExports


class FlextLazyDecoder(FlextLazyExports):
    """Read the classes, bases and members a module's code declares.

    Everything is read on first use and kept for the life of the process.
    """

    __slots__ = ("class_cache", "code_cache", "import_cache")

    generic_scope_prefix: str = "<generic parameters of "
    """Name prefix of the code that holds a PEP 695 class statement."""

    def __init__(self) -> None:
        """Initialize the empty code caches."""
        super().__init__()
        self.code_cache: MutableMapping[str, CodeType] = {}
        self.class_cache: MutableMapping[
            str, Mapping[str, tuple[CodeType, CodeType]]
        ] = {}
        self.import_cache: MutableMapping[str, Mapping[str, tuple[str, str]]] = {}

    def _module_code(self, module_path: str) -> CodeType:
        """Return the compiled code of ``module_path`` without importing it.

        The code is read once per process by the standard path-based finder's
        own loader, so an import hook (assertion rewriting, a type-checking
        claw) neither hides nor alters it, and is kept in memory for every
        later read of the same module.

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
        memory for every later read of the module. A name two statements
        declare is left out: only the loaded module tells which one ran.

        Returns:
            ``{qualname: (body, scope holding its statement)}``.

        """
        cached = self.class_cache.get(module_path)
        if cached is not None:
            return cached
        classes: dict[str, tuple[CodeType, CodeType]] = {}
        repeated: set[str] = set()
        pending = [self._module_code(module_path)]
        while pending:
            scope = pending.pop()
            for const in scope.co_consts:
                if not isinstance(const, CodeType):
                    continue
                if not const.co_flags & inspect.CO_OPTIMIZED:
                    if const.co_qualname in classes:
                        repeated.add(const.co_qualname)
                    classes[const.co_qualname] = (const, scope)
                    pending.append(const)
                elif const.co_name.startswith(self.generic_scope_prefix):
                    pending.append(const)
        for name in [*classes] if repeated else ():
            if any(f"{name}.".startswith(f"{twice}.") for twice in repeated):
                del classes[name]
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
            TypeError: If a base is not a dotted name, the statement passes
                keywords (a metaclass) or a decorator may change the class.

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
        start = index + (4 if generic else 3)
        for position, (opcode, argument) in enumerate(units[start:], start + 1):
            if opcode in {op["CALL"], op["CALL_FUNCTION_EX"]}:
                if None in bases or units[position][0] == op["CALL"]:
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
            f"class {module_path}.{qualname} has a decorator, or a base or keyword "
            "that is not a dotted name"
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
            The member names in binding order, each of ``__slots__`` included.

        """
        body, _ = self._class_statement(module_path, qualname)
        store, stored = dis.opmap["STORE_NAME"], dict[str, None]()
        for previous, (opcode, argument) in pairwise(self._units(body)):
            if opcode == store:
                name = body.co_names[argument]
                stored[name] = None
                if name == "__slots__":
                    stored.update(self._slot_names(body, previous))
        return tuple(stored)

    @staticmethod
    def _slot_names(body: CodeType, unit: tuple[int, int]) -> dict[str, None]:
        """Return the names a constant ``__slots__`` adds to its class.

        Raises:
            ImportError: If the body computes them.

        """
        opcode, argument = unit
        slots = body.co_consts[argument] if opcode == dis.opmap["LOAD_CONST"] else None
        if isinstance(slots, str):
            return {slots: None}
        if isinstance(slots, tuple):
            return dict.fromkeys(map(str, slots))
        msg = f"class {body.co_qualname} computes its __slots__"
        raise ImportError(msg)

    @staticmethod
    def _super_names(codes: Iterable[CodeType]) -> frozenset[str] | None:
        """Return the names functions read from ``super``, nested ones included.

        ``super().name`` compiles to one instruction that carries the name. Any
        other use hands the object on, so the names it reads are unknown.

        Returns:
            The names, or ``None`` when any name may be read.

        """
        found: set[str] = set()
        read = dis.opmap["LOAD_SUPER_ATTR"]
        pending = list(codes)
        while pending:
            code = pending.pop()
            if not code.co_flags & inspect.CO_OPTIMIZED:
                continue
            pending.extend(c for c in code.co_consts if isinstance(c, CodeType))
            if "super" not in code.co_names:
                continue
            units = FlextLazyDecoder._units(code)
            loads = {(code.co_names.index("super") << 1) | flag for flag in (0, 1)}
            named = [argument >> 2 for opcode, argument in units if opcode == read]
            opened = sum(
                opcode == dis.opmap["LOAD_GLOBAL"] and argument in loads
                for opcode, argument in units
            )
            if opened != len(named):
                return None
            found.update(code.co_names[index] for index in named)
        return frozenset(found)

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
        flext-cli (377 ms against 5.7 ms).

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


__all__: list[str] = ["FlextLazyDecoder"]
