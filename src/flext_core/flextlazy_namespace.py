"""Class facades composed by MRO whose parts load on first use.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import builtins
import inspect
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from functools import cached_property, partialmethod
from importlib.machinery import PathFinder
from itertools import count
from threading import RLock, get_ident
from typing import TYPE_CHECKING, override
from weakref import WeakKeyDictionary, WeakSet, WeakValueDictionary

from flext_core.flextlazy_decoder import FlextLazyDecoder

if TYPE_CHECKING:
    from flext_core import t

PLAIN: frozenset[str] = frozenset({
    *vars(type("Plain", (), {})),
    "__annotations__",
    "__classcell__",
    "__classdictcell__",
    "__orig_bases__",
    "__parameters__",
    "__qualname__",
    "__slots__",
    "__type_params__",
})
"""The special names a class body stores without defining a special method."""

type ClassNode = tuple[str, str]
"""A class by defining module and qualified name."""


class FlextLazy(FlextLazyDecoder):
    """Resolve package exports and facade members on first use.

    A facade declares its parts as ``(package, exported name)``. Reading a
    missing name decodes the C3 order of the parts, imports only the first
    class that stores the name and makes it a real base of the facade, so it
    answers natively from then on. Python never asks the metaclass for a name
    ``super`` misses, for a special method or for ``__init_subclass__``: the
    parts that store those are loaded before Python looks.
    """

    __slots__ = (
        "facades",
        "followed",
        "following",
        "live",
        "lock",
        "members",
        "nodes",
        "orders",
        "serial",
        "specials",
        "supers",
        "unread",
        "waiting",
    )

    def __init__(self) -> None:
        """Initialize the empty facade registry."""
        super().__init__()
        self.lock = RLock()
        # Numbers the classes that repeat the name of another one.
        self.serial = count(1)
        # The order in which every ``super`` of a class already continues.
        self.followed: WeakKeyDictionary[type, tuple[type, ...]] = WeakKeyDictionary()
        # Classes whose ``super`` continuations a thread is loading.
        self.following: set[tuple[type, int]] = set()
        self.facades: WeakKeyDictionary[type, tuple[ClassNode, ...]] = (
            WeakKeyDictionary()
        )
        # Facades by part package, until their order is first decoded.
        self.unread: dict[str, WeakSet[type]] = {}
        self.orders: WeakKeyDictionary[type, tuple[ClassNode, ...]] = (
            WeakKeyDictionary()
        )
        # Facades with a loaded part that waits for the class hiding its names.
        self.waiting: WeakSet[type] = WeakSet()
        # Classes no module attribute reaches: parametrized generics, locals.
        self.live: WeakValueDictionary[ClassNode, type] = WeakValueDictionary()
        self.nodes: WeakKeyDictionary[type, ClassNode] = WeakKeyDictionary()
        self.members: dict[ClassNode, frozenset[str]] = {}
        self.specials: dict[ClassNode, frozenset[str]] = {}
        self.supers: dict[ClassNode, frozenset[str]] = {}

    @override
    def get(
        self,
        name: str,
        lazy_imports: Mapping[str, str | tuple[str, str]],
        module_globals: t.ModuleGlobals,
        module_name: str,
    ) -> t.ModuleGlobalValue:
        """Resolve a declared export; a facade part becomes a real base.

        Returns:
            The value exported by the declared module.

        """
        value = super().get(name, lazy_imports, module_globals, module_name)
        if isinstance(value, type):
            self.adopt(value)
        return value

    def declare(self, facade: type, parts: Sequence[ClassNode]) -> None:
        """Register the ordered parts of ``facade``.

        Raises:
            TypeError: If ``facade`` cannot take its parts as its only bases.

        """
        if facade.__bases__ != (FlextLazyNamespace,):
            msg = f"lazy facade {facade.__qualname__} must declare no other base"
            raise TypeError(msg)
        with self.lock:
            self.facades[facade] = tuple(parts)
            for package, _ in parts:
                self.unread.setdefault(package, WeakSet()).add(facade)

    def compose(self, cls: type) -> None:
        """Load what a facade must answer before the bases that follow it.

        ``class X(Facade, Other)`` reads ``Other`` natively, so an unloaded
        part of ``Facade`` that stores one of those names is loaded first.
        """
        facades = self._facades(cls)
        if not facades:
            return
        if cls.__new__ is not FlextLazyNamespace.__new__:
            self.complete(cls)
        self.follow_super(cls)
        if all(
            klass in facades[0].__mro__
            for klass in cls.__mro__[cls.__mro__.index(facades[0]) :]
        ):
            return
        order = self.order(cls)
        for facade in facades:
            inside = set(self.order(facade))
            after: set[str] = set()
            for node in reversed(order):
                if node not in inside:
                    after |= self.member_names(node)
                elif (
                    after & self.member_names(node)
                    and self.loaded(node) not in facade.__mro__
                ):
                    self._take(cls, node)

    def complete(self, cls: type, only: str | None = None) -> None:
        """Load the parts of ``cls`` that store a special method, or ``only`` it."""
        missing = [
            node
            for node in (self.order(cls) if self._facades(cls) else ())
            if (stored := self._special_names(node))
            and (only is None or only in stored)
            and self.loaded(node) not in cls.__mro__
        ]
        if missing:
            self._take(cls, *missing)

    def follow_super(self, cls: type) -> None:
        """Load the classes that ``super`` in a loaded one continues to."""
        running = cls, get_ident()
        if self.followed.get(cls) is cls.__mro__:
            return
        if running in self.following:
            # Loading for this same walk: it looks again when the load ends.
            return
        self.following.add(running)
        tried: set[ClassNode] = set()
        try:
            while (found := self._continuation(cls, tried)) is not None:
                tried.add(found)
                # A module still importing settles the facade when it exports.
                if found[0] not in sys.modules or self.loaded(found) is not None:
                    self._take(cls, found)
            if not tried:
                self.followed[cls] = cls.__mro__
        finally:
            self.following.discard(running)

    def _continuation(self, cls: type, tried: set[ClassNode]) -> ClassNode | None:
        """Return the first class ``super`` needs that ``cls`` does not have yet."""
        order = (self.node(cls), *self.order(cls))
        present = {self.node(klass) for klass in cls.__mro__}
        for index, node in enumerate(order):
            if node not in present or not (reads := self._super_reads(node)):
                continue
            names = set(reads)
            for later in order[index + 1 :]:
                if not names:
                    break
                stored = names & self.member_names(later)
                if stored and later not in present and later not in tried:
                    return later
                names -= stored
        return None

    def _take(self, cls: type, *nodes: ClassNode) -> None:
        """Load the classes of ``nodes`` into every facade ``cls`` inherits."""
        self.adopt(*(self.load_class(node) for node in nodes))
        for facade in self._facades(cls):
            for node in nodes:
                if node in self.order(facade) and (
                    self.loaded(node) not in facade.__mro__
                ):
                    self.settle(facade, node)

    def _facades(self, cls: type) -> list[type]:
        """Return the facades in the order of ``cls``, itself included."""
        return [klass for klass in cls.__mro__ if klass in self.facades]

    def names(self, cls: type) -> set[str]:
        """Return the member names the parts of ``cls`` store; none is loaded."""
        if not self._facades(cls):
            return set()
        return set().union(*map(self.member_names, self.order(cls)))

    def order(self, facade: type) -> tuple[ClassNode, ...]:
        """Return the C3 order of the classes ``facade`` inherits, once.

        Returns:
            The classes after ``facade`` itself, builtins left out.

        """
        found = self.orders.get(facade)
        if found is None:
            parts = self.facades.get(facade)
            if parts is None:
                chains = [self._live_chain(base) for base in facade.__bases__]
                found = tuple(
                    self.c3_merge([*chains, [chain[0] for chain in chains if chain]])
                )
            else:
                found = self.linearize([self.part_module(part) for part in parts])
            with self.lock:
                self.orders[facade] = found
                for package, _ in parts or ():
                    self.unread[package].discard(facade)
        return found

    def resolve(self, cls: type, name: str) -> bool:
        """Load the class that ``cls`` inherits ``name`` from.

        Returns:
            Whether a class declares ``name``.

        """
        if not self._facades(cls):
            return False
        order = self.order(cls)
        owner = next((node for node in order if name in self.member_names(node)), None)
        if owner is None:
            return False
        self._take(cls, owner)
        return True

    def chain(self, cls: type) -> list[type]:
        """Return the ``__mro__`` of a class that inherits a facade.

        A facade shows exactly the classes it settled, so one its own facade
        part gains waits for ``settle``. Any other class merges its bases, and
        follows its declared order once decoded. The replaceable base is last.

        Returns:
            The class and every loaded class it inherits.

        """
        ends = (FlextLazyNamespace, object)
        with self.lock:
            bases = [base for base in cls.__bases__ if base not in ends]
            chains = [
                [klass for klass in base.__mro__ if klass not in ends] for base in bases
            ]
            if cls in self.facades:
                inherited = dict.fromkeys(klass for chain in chains for klass in chain)
                native = [
                    klass
                    for klass in inherited
                    if klass.__module__ == builtins.__name__ and klass not in bases
                ]
                return [cls, *bases, *native, *ends]
            place = {node: index for index, node in enumerate(self.orders.get(cls, ()))}
            found = {
                klass: place.get(self.node(klass))
                for chain in chains
                for klass in chain
            }
            known = {
                klass: index for klass, index in found.items() if index is not None
            }
            merged = (
                sorted(known, key=known.__getitem__)
                if len(known) == len(found)
                else self.c3_merge([*chains, bases])
            )
        return [cls, *merged, *ends]

    def adopt(self, *parts: type) -> None:
        """Make loaded classes real bases of every facade that inherits them."""
        loaded = {self.node(part): part for part in parts}
        with self.lock:
            unread = [
                facade
                for package, facades in self.unread.items()
                if any(f"{module}.".startswith(f"{package}.") for module, _ in loaded)
                for facade in facades
            ]
        for facade in unread:
            self.order(facade)
        with self.lock:
            affected = [
                facade
                for facade in self.facades
                if facade in self.waiting
                or any(
                    node in loaded and loaded[node] not in facade.__mro__
                    for node in self.orders.get(facade, ())
                )
            ]
        for facade in affected:
            self.settle(facade)

    def settle(self, facade: type, owner: ClassNode | None = None) -> None:
        """Give ``facade`` its loaded classes as bases, in declared C3 order.

        A loaded class whose name an unloaded one hides would answer in its
        place, so the hiding class is loaded first. While the package is still
        importing, only ``owner``, which is being read, may load it; the other
        classes wait for the next export.
        """
        order = self.order(facade)
        for node in order:
            self.member_names(node)
        while True:
            with self.lock:
                live = {node: found for node in order if (found := self.loaded(node))}
                hidden = self._hidden(order, live)
                blocking = hidden.get(owner) if owner else None
                if blocking is None and hidden and not self._importing(facade, order):
                    blocking = next(iter(hidden.values()))
                if blocking is None:
                    (self.waiting.add if hidden else self.waiting.discard)(facade)
                    present = set(facade.__bases__)
                    bases = [
                        klass
                        for node, klass in live.items()
                        if klass in present or node not in hidden
                    ]
                    if set(bases) - present:
                        facade.__bases__ = (*bases, FlextLazyNamespace)
                    break
            # Another thread may hold the module lock: import outside ours.
            self.adopt(self.load_class(blocking))
        heirs = [facade]
        while heirs:
            heir = heirs.pop()
            self.follow_super(heir)
            heirs.extend(type.__subclasses__(heir))

    @staticmethod
    def _importing(facade: type, order: Sequence[ClassNode]) -> bool:
        """Return whether this thread is executing a module of these packages."""
        roots = {name.partition(".")[0] for name, _ in order}
        roots.add(facade.__module__.partition(".")[0])
        frame = inspect.currentframe()
        while frame is not None:
            if (
                frame.f_code.co_name == "<module>"
                and str(frame.f_globals.get("__name__")).partition(".")[0] in roots
            ):
                return True
            frame = frame.f_back
        return False

    def _hidden(
        self, order: Sequence[ClassNode], live: Mapping[ClassNode, type]
    ) -> dict[ClassNode, ClassNode]:
        """Return each loaded class that must wait, with the unloaded cause.

        A class waits while an unloaded one hides its names, and so does every
        class that inherits it or whose names it hides in turn.
        """
        hidden: dict[ClassNode, ClassNode] = {}
        while True:
            known = len(hidden)
            absent: dict[str, ClassNode] = {}
            for node in order:
                stored = self.member_names(node)
                if node in live:
                    cause = next(
                        (absent[name] for name in stored if name in absent), None
                    )
                    cause = cause or next(
                        (
                            hidden[base]
                            for base in map(self.node, live[node].__mro__)
                            if base in hidden
                        ),
                        None,
                    )
                    if cause is None:
                        continue
                    hidden.setdefault(node, cause)
                else:
                    cause = node
                absent.update(dict.fromkeys(stored, cause))
            if len(hidden) == known:
                return hidden

    def linearize(self, parts: Sequence[ClassNode]) -> tuple[ClassNode, ...]:
        """Return the C3 order of ``class X(*parts)`` without importing a part.

        Returns:
            The classes in resolution order.

        Raises:
            ImportError: If a class statement or base cannot be decoded.

        """
        chains: dict[ClassNode, list[ClassNode]] = {}

        def chain(node: ClassNode) -> list[ClassNode]:
            if node not in chains:
                loaded = self._bound(node)
                if isinstance(loaded, FlextLazyNamespaceMeta):
                    # Its module may still owe the parts: wait for that import.
                    self.load(node[0])
                loaded = self.loaded(node)
                if loaded is not None and loaded not in self.facades:
                    chains[node] = self._live_chain(loaded)
                else:
                    bases = self._base_nodes(node)
                    chains[node] = [
                        node,
                        *self.c3_merge([*(chain(base) for base in bases), bases]),
                    ]
            return chains[node]

        try:
            return tuple(self.c3_merge([*(chain(part) for part in parts), parts]))
        except (TypeError, LookupError, AttributeError) as exc:
            msg = f"inheritance order of {tuple(parts)!r} cannot be decoded: {exc}"
            raise ImportError(msg) from exc

    def _base_nodes(self, node: ClassNode) -> list[ClassNode]:
        """Return the bases of ``node``; a nested facade answers its own parts.

        Returns:
            The base classes in declared order, builtins left out.

        Raises:
            TypeError: If a base is not a dotted name and ``node`` is no facade.

        """
        parts: tuple[ClassNode, ...] | None = None
        try:
            paths = self._class_bases(*node)
        except TypeError:
            # Only a facade passes a metaclass; its module imports no part.
            parts = self.facades.get(self.load_class(node))
            if parts is None:
                raise
            return [self.part_module(part) for part in parts]
        found = [self._base_node(*node, path) for path in paths]
        return [base for base in found if base is not None]

    def _live_chain(self, cls: type) -> list[ClassNode]:
        """Return the full order of a loaded class, unloaded parts included.

        Returns:
            ``cls`` and every class it inherits, builtins left out.

        """
        if cls.__module__ == builtins.__name__ or cls is FlextLazyNamespace:
            return []
        partial = any(klass in self.facades for klass in cls.__mro__)
        chain = [
            klass
            for klass in ((cls,) if partial else cls.__mro__)
            if klass.__module__ != builtins.__name__
        ]
        for klass in chain:
            node = self.node(klass)
            self.live[node] = klass
            self.members.setdefault(node, self.public_names(vars(klass)))
        nodes = [self.node(klass) for klass in chain]
        return [*nodes, *self.order(cls)] if partial else nodes

    def part_module(self, part: ClassNode) -> ClassNode:
        """Follow a published name, or a class nested in it, to its module.

        Returns:
            The declaring module and the class name.

        Raises:
            ImportError: If a package on the way does not export the name.

        """
        module, exported = part
        name, _, nested = exported.partition(".")
        while self._is_package(module):
            exports: Mapping[str, str | tuple[str, str]] = vars(self.load(module)).get(
                "_LAZY_IMPORTS", {}
            )
            entry = exports.get(name)
            if entry is None:
                msg = f"package {module!r} exports no lazy part {name!r}"
                raise ImportError(msg, name=module)
            target = self._norm_entry(module, name, entry)
            module, name = (target, name) if isinstance(target, str) else target
        return self._declared(module, f"{name}.{nested}" if nested else name)

    def _declared(self, module: str, name: str) -> ClassNode:
        """Return the class ``name`` of ``module`` is; an alias is read live.

        Returns:
            The class by its defining module and qualified name.

        Raises:
            TypeError: If the name is bound to something else.

        """
        if name in self._module_classes(module):
            return module, name
        found: object = self.load(module)
        for step in name.split("."):
            found = getattr(found, step)
        if not isinstance(found, type):
            msg = f"{module}.{name} is not a class"
            raise TypeError(msg)
        return self.node(found)

    def _is_package(self, module_path: str) -> bool:
        """Return whether ``module_path`` names a package, without loading it."""
        cached = sys.modules.get(module_path)
        if cached is not None:
            return hasattr(cached, "__path__")
        parent = module_path.rpartition(".")[0]
        spec = PathFinder.find_spec(
            module_path, self.load(parent).__path__ if parent else None
        )
        return spec is not None and spec.submodule_search_locations is not None

    def _base_node(
        self, module_path: str, qualname: str, base: tuple[str, ...]
    ) -> ClassNode | None:
        """Return the class one decoded base names.

        Returns:
            The class statement that defines the base, or ``None`` for a builtin.

        Raises:
            LookupError: When no class statement, import or builtin binds it.

        """
        head, *path = base
        scope = qualname.rpartition(".")[0]
        classes = self._module_classes(module_path)
        for name in (f"{scope}.{head}" if scope else "", head):
            if name in classes and name != qualname:
                return module_path, ".".join((name, *path))
        route = self._import_route(module_path, head)
        if route is None:
            if path or not isinstance(getattr(builtins, head, None), type):
                msg = f"class {module_path}.{qualname} names an undecodable base {head}"
                raise LookupError(msg)
            return None
        module, name = route
        if self._is_package(module) and name in vars(self.load(module)).get(
            "_LAZY_IMPORTS", {}
        ):
            module, name = self.part_module(route)
        return self._declared(module, ".".join((name, *path)))

    def member_names(self, node: ClassNode) -> frozenset[str]:
        """Return the names the class body of ``node`` stores.

        Returns:
            The non-dunder member names.

        """
        names = self.members.get(node)
        if names is None:
            names = self.public_names(self._class_members(*node))
            self.members[node] = names
        return names

    def _special_names(self, node: ClassNode) -> frozenset[str]:
        """Return the special methods the class body of ``node`` stores."""
        found = self.specials.get(node)
        if found is None:
            live = self.loaded(node)
            stored = self._class_members(*node) if live is None else vars(live)
            found = frozenset(stored).difference(self.public_names(stored), PLAIN)
            self.specials[node] = found
        return found

    def _super_reads(self, node: ClassNode) -> frozenset[str]:
        """Return the names a loaded class may read through ``super``."""
        found = self.supers.get(node)
        if found is None:
            live = self.loaded(node)
            values = () if live is None else tuple(vars(live).values())
            found = self._super_names(
                getattr(function, "__code__", None)
                for value in values
                for function in (
                    inspect.unwrap(getattr(value, "__func__", value)),
                    *(
                        (value.fget, value.fset)
                        if isinstance(value, property)
                        else (value.func,)
                        if isinstance(value, (cached_property, partialmethod))
                        else ()
                    ),
                )
            )
            self.supers[node] = found
        return found

    def node(self, klass: type) -> ClassNode:
        """Return the module and qualified name of ``klass``.

        A second class under a name another one holds (a local class, a dynamic
        one) gets a name of its own, so the two never share their members.
        """
        known = self.nodes.get(klass)
        if known is not None:
            return known
        plain = klass.__module__, klass.__qualname__
        bound = self._bound(plain)
        if bound is klass:
            with self.lock:
                before = self.live.get(plain)
                if before is not None and before is not klass:
                    # The module bound the name again: the first class is renamed.
                    self.nodes.pop(before, None)
                self.live[plain] = klass
                self.nodes[klass] = plain
            return plain
        with self.lock:
            found = self.nodes.get(klass)
            if found is None:
                taken = bound is not None or self.live.get(plain) is not None
                name = f"{plain[1]}#{next(self.serial)}" if taken else plain[1]
                found = plain[0], name
                self.nodes[klass] = found
                self.live[found] = klass
                self.members.pop(found, None)
            return found

    @staticmethod
    def public_names(names: Iterable[str]) -> frozenset[str]:
        """Return ``names`` without the dunder ones every class body stores."""
        return frozenset(
            name
            for name in names
            if not (name.startswith("__") and name.endswith("__"))
        )

    def loaded(self, node: ClassNode) -> type | None:
        """Return the class of ``node`` when its module already defined it."""
        return self._bound(node) or self.live.get(node)

    @staticmethod
    def _bound(node: ClassNode) -> type | None:
        """Return the class the module attributes of ``node`` reach."""
        found: object = sys.modules.get(node[0])
        for name in node[1].split("."):
            if found is None:
                return None
            found = vars(found).get(name)
        return found if isinstance(found, type) else None

    def load_class(self, node: ClassNode) -> type:
        """Import the class of ``node``.

        Returns:
            The class.

        Raises:
            ImportError: If its module fails or does not define the class.

        """
        try:
            self.load(node[0])
        except AttributeError as exc:
            msg = f"lazy part {node[0]}.{node[1]} failed to load"
            raise ImportError(msg, name=node[0]) from exc
        found = self.loaded(node)
        if found is None:
            msg = f"lazy part {node[0]}.{node[1]} is not a loaded class"
            raise ImportError(msg, name=node[0])
        return found

    @staticmethod
    def c3_merge[N](sequences: Sequence[Sequence[N]]) -> list[N]:
        """Merge base linearizations by the C3 rule ``type`` applies.

        Returns:
            The merged order.

        Raises:
            TypeError: When the sequences admit no consistent order.

        """
        merged: list[N] = []
        pending = [list(reversed(sequence)) for sequence in sequences if sequence]
        tails = Counter(item for sequence in pending for item in sequence[:-1])
        while pending:
            head = next((seq[-1] for seq in pending if not tails[seq[-1]]), None)
            if head is None:
                msg = "lazy parts admit no consistent method resolution order"
                raise TypeError(msg)
            merged.append(head)
            for sequence in pending:
                if sequence[-1] == head:
                    sequence.pop()
                    if sequence:
                        tails[sequence[-1]] -= 1
            pending = [sequence for sequence in pending if sequence]
        return merged


lazy = FlextLazy()
"""Shared lazy owner of package exports and facade members."""


class FlextLazyNamespaceMeta(type):
    """Metaclass that loads the class a facade inherits a missing name from."""

    @override
    def __new__(
        mcs, name: str, bases: tuple[type, ...], namespace: dict[str, object]
    ) -> type:
        """Give a class without bases the replaceable facade base.

        Returns:
            The created class.

        """
        root = globals().get("FlextLazyNamespace")
        for base in bases:
            lazy.complete(base, "__init_subclass__")
        return super().__new__(
            mcs, name, bases or (() if root is None else (root,)), namespace
        )

    def __init__(cls, *args: object, **kwargs: object) -> None:
        """Keep native lookup order when another base follows a facade."""
        super().__init__(*args, **kwargs)
        lazy.compose(cls)

    @override
    def mro(cls) -> list[type]:
        """Order the loaded classes as the complete inheritance does.

        Returns:
            The resolution order.

        """
        root = globals().get("FlextLazyNamespace")
        if any(root in base.__mro__ for base in cls.__bases__):
            return lazy.chain(cls)
        return super().mro()

    @override
    def __dir__(cls) -> list[str]:
        """List the names of every part, loaded or not.

        Returns:
            The attribute names.

        """
        return [*{*super().__dir__(), *lazy.names(cls)}]

    def __getattr__(cls, name: str) -> object:
        """Load the class ``cls`` inherits ``name`` from, then read it natively.

        Returns:
            The class attribute.

        Raises:
            AttributeError: When no part declares ``name``.

        """
        if not (name.startswith("__") and name.endswith("__")) and lazy.resolve(
            cls, name
        ):
            return super().__getattribute__(name)
        msg = f"type object {cls.__name__!r} has no attribute {name!r}"
        raise AttributeError(msg, name=name, obj=cls)


class FlextLazyNamespace(metaclass=FlextLazyNamespaceMeta):
    """Base a facade keeps after its loaded parts."""

    if not TYPE_CHECKING:

        def __new__(cls, *args: object, **kwargs: object) -> object:
            """Load the special methods of the parts before Python uses one.

            Returns:
                The new instance.

            Raises:
                TypeError: If no part takes the arguments.

            """
            lazy.complete(cls)
            if cls.__new__ is not FlextLazyNamespace.__new__:
                return cls.__new__(cls, *args, **kwargs)
            if (args or kwargs) and cls.__init__ is object.__init__:
                msg = f"{cls.__name__}() takes no arguments"
                raise TypeError(msg)
            return object.__new__(cls)

        def __dir__(self) -> list[str]:
            """List the instance names and those of every part.

            Returns:
                The attribute names.

            """
            return [*{*super().__dir__(), *lazy.names(type(self))}]

        def __getattr__(self, name: str) -> object:
            """Read an instance attribute from the part that declares it.

            Returns:
                The bound attribute.

            """
            getattr(type(self), name)
            return object.__getattribute__(self, name)


def lazy_namespace(facade: type, parts: Sequence[ClassNode]) -> None:
    """Declare the parts ``facade`` inherits, in MRO order."""
    lazy.declare(facade, parts)


__all__: list[str] = [
    "FlextLazy",
    "FlextLazyNamespace",
    "FlextLazyNamespaceMeta",
    "lazy_namespace",
]
