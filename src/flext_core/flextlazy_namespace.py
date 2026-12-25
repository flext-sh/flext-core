"""Class facades composed by MRO whose parts load on first use.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import builtins
import inspect
import sys
from collections import Counter
from collections.abc import Callable, Container, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager, suppress
from importlib.machinery import PathFinder
from itertools import count
from threading import RLock, get_ident
from types import CodeType, FunctionType
from typing import TYPE_CHECKING, Generic, override
from weakref import WeakKeyDictionary, WeakSet, WeakValueDictionary, finalize

from flext_core.flextlazy_decoder import FlextLazyDecoder

if TYPE_CHECKING:
    from flext_core import t

PLAIN: frozenset[str] = frozenset({
    *vars(type("Plain", (), {})),
    "__annotations__",
    "__classcell__",
    "__classdictcell__",
    "__firstlineno__",
    "__orig_bases__",
    "__parameters__",
    "__qualname__",
    "__slots__",
    "__static_attributes__",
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

    Static introspection reads the class without asking anybody, so it sees the
    loaded parts only: ``inspect.getattr_static``, ``inspect.signature``, a
    special method ``object`` has too, read from the class itself, and the
    ``issubclass`` and ``isinstance`` checks of ``Protocol`` and ``ABC``, which
    also remember a negative answer. A part imported by the path of its module,
    or while its package was importing, becomes a base at the next lazy read. A
    name added to a class after its body is known once that class is loaded.
    Another thread may read a value the ``__init_subclass__`` of a facade is
    still replacing.
    """

    __slots__ = (
        "completed",
        "facades",
        "following",
        "live",
        "lock",
        "members",
        "nodes",
        "orders",
        "owed",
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
        # What a thread is loading for a class: it looks again when that ends.
        self.following: set[tuple[type, str, int]] = set()
        self.facades: WeakKeyDictionary[type, tuple[ClassNode, ...]] = (
            WeakKeyDictionary()
        )
        # Facades by part package and part name, until their order is decoded.
        self.unread: dict[str, WeakSet[type]] = {}
        self.orders: WeakKeyDictionary[type, tuple[ClassNode, ...]] = (
            WeakKeyDictionary()
        )
        # Facades to settle again once their packages stop importing.
        self.waiting: WeakSet[type] = WeakSet()
        # Facades their parts owe an ``__init_subclass__``, each with its lock.
        self.owed: WeakKeyDictionary[type, RLock] = WeakKeyDictionary()
        # Classes that have every special method of their parts.
        self.completed: WeakSet[type] = WeakSet()
        # Every class met alive, also those no module attribute reaches.
        self.live: WeakValueDictionary[ClassNode, type] = WeakValueDictionary()
        self.nodes: WeakKeyDictionary[type, ClassNode] = WeakKeyDictionary()
        self.members: dict[ClassNode, frozenset[str]] = {}
        self.specials: dict[ClassNode, frozenset[str]] = {}
        self.supers: WeakKeyDictionary[type, frozenset[str] | None] = (
            WeakKeyDictionary()
        )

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
            self.owed[facade] = RLock()
            for package, name in parts:
                for key in (package, name.rpartition(".")[2]):
                    self.unread.setdefault(key, WeakSet()).add(facade)
        for package, name in parts:
            published = vars(sys.modules.get(package, builtins)).get(name)
            if isinstance(published, type):
                self.adopt(published)
        if self._super_reads(self.node(facade)) != frozenset():
            self._follow_super(facade)

    def compose(self, cls: type) -> None:
        """Load what a facade must answer before the other bases do.

        ``class X(Facade, Other)`` reads ``Other`` natively, so an unloaded
        part of ``Facade`` that stores one of those names is loaded first. A
        part that ``cls`` inherits through another base joins the facade too.
        """
        facades = self._facades(cls)
        if not facades:
            return
        self._complete_new(cls)
        self._follow_super(cls)
        if all(klass in facades[0].__mro__ for klass in cls.__mro__[1:]):
            return
        order = self.order(cls)
        present = {self.node(klass) for klass in cls.__mro__}
        for facade in facades:
            inside = set(self.order(facade))
            after: set[str] = set()
            for node in reversed(order):
                if node not in inside:
                    after |= self.member_names(node)
                elif (
                    node in present or after & self.member_names(node)
                ) and self.loaded(node) not in facade.__mro__:
                    self._take(cls, node)

    def complete(self, cls: type, only: str | None = None) -> None:
        """Load the parts of ``cls`` that store a special method, or ``only`` it.

        A foreign ``__getattr__`` or ``__setattr__`` answers an instance before
        the lazy one does, so nothing may be missing when a class has one:
        every part is loaded, unless the metaclass knows that it asks the class.
        """
        if cls in self.completed or not self._facades(cls):
            return
        with self._once(cls, only or "special") as first:
            if first:
                self._load_specials(cls, only)

    @contextmanager
    def _once(self, cls: type, purpose: str) -> Generator[bool]:
        """Tell whether this thread is not already loading ``purpose`` of ``cls``.

        Yields:
            ``False`` for a nested request, which the outer one completes.

        """
        running = cls, purpose, get_ident()
        first = running not in self.following
        self.following.add(running)
        try:
            yield first
        finally:
            if first:
                self.following.discard(running)

    def _missing(self, cls: type, node: ClassNode) -> bool:
        """Return whether ``cls`` lacks the class of ``node`` and may load it now.

        A module this thread is still executing may not have the class yet.
        """
        loaded = self.loaded(node)
        return loaded not in cls.__mro__ and (
            loaded is not None or not self._running(node[0].__eq__)
        )

    def _load_specials(self, cls: type, only: str | None) -> None:
        """Load the parts of ``cls`` that store a special method, or ``only`` it."""
        order = self.order(cls)
        every = (
            only is None
            and isinstance(cls, FlextLazyNamespaceMeta)
            and self._answers_alone(cls, order)
        )
        for node in order:
            stored = self._special_names(node)
            if (every or (only in stored if only else stored)) and self._missing(
                cls, node
            ):
                self._take(cls, node)
        if only is None and not self._importing(order):
            self.completed.add(cls)

    def _answers_alone(
        self, cls: FlextLazyNamespaceMeta, order: Sequence[ClassNode]
    ) -> bool:
        """Return whether a class answers an attribute without asking ``cls``."""
        hooks = {"__delattr__", "__getattr__", "__getattribute__", "__setattr__"}
        asking = cls._lazy_asking()
        return any(
            hooks & self._special_names(node)
            for node in order
            if self.loaded(node) not in asking
        ) or any(
            hooks & vars(klass).keys() for klass in cls.__mro__ if klass not in asking
        )

    def _complete_new(self, cls: type) -> None:
        """Load every special method once a loaded part answers ``__new__``."""
        if cls.__new__ is not FlextLazyNamespace.__new__:
            self.complete(cls)

    def hook(self, cls: type) -> None:
        """Run the ``__init_subclass__`` the parts of a facade owe it, once.

        A hook that fails is owed again, and its error escapes on every read.
        """
        for facade in reversed(self._facades(cls)):
            owed = self.owed.get(facade)
            if owed is None:
                continue
            if not any(
                "__init_subclass__" in self._special_names(node)
                for node in self.order(facade)
            ):
                self.owed.pop(facade, None)
                continue
            with self._once(facade, "hook") as first:
                if not first:
                    return
                self.complete(facade, "__init_subclass__")
                # The hook may import the very module this thread is importing.
                if owed.acquire(blocking=not self._running("__main__".__ne__)):
                    try:
                        self._run_hook(facade)
                    finally:
                        owed.release()
            if facade in self.owed:
                return
            for heir in type.__subclasses__(facade):
                # It was read while this hook ran, and waited for its turn.
                self.hook(heir)

    def _run_hook(self, facade: type) -> None:
        """Run the hook of ``facade`` once every part that stores one is a base."""
        if facade not in self.owed:
            return
        # The hook that failed in another thread left the facade without parts.
        self.complete(facade, "__init_subclass__")
        if any(
            "__init_subclass__" in self._special_names(node)
            and self.loaded(node) not in facade.__mro__
            for node in self.order(facade)
        ):
            self.waiting.add(facade)
            return
        owner = next(
            klass for klass in facade.__mro__[1:] if "__init_subclass__" in vars(klass)
        )
        try:
            vars(owner)["__init_subclass__"].__func__(facade)
        except BaseException:
            # No part answers for a class whose creation did not end.
            facade.__bases__ = (FlextLazyNamespace,)
            self.completed.discard(facade)
            raise
        self.owed.pop(facade, None)

    def _follow_super(self, cls: type) -> None:
        """Load the classes that ``super`` in a loaded one continues to."""
        with self._once(cls, "super") as first:
            tried: set[ClassNode] = set()
            while first and (found := self._continuation(cls, tried)) is not None:
                tried.add(found)
                if self._missing(cls, found):
                    self._take(cls, found)

    def _continuation(self, cls: type, tried: set[ClassNode]) -> ClassNode | None:
        """Return the first class ``super`` needs that ``cls`` does not have yet."""
        order = (self.node(cls), *self.order(cls))
        present = {self.node(klass) for klass in cls.__mro__}
        for index, node in enumerate(order):
            if node not in present:
                continue
            found = self._next_read(node, order[index + 1 :], {*present, *tried})
            if found is not None:
                return found
        return None

    def _next_read(
        self, node: ClassNode, later: Sequence[ClassNode], present: Container[ClassNode]
    ) -> ClassNode | None:
        """Return the first class of ``later`` that ``super`` in ``node`` misses."""
        reads = self._super_reads(node)
        names = set(reads or ())
        for found in later:
            if reads is not None and not names:
                break
            stored = names & self.member_names(found)
            if (stored or reads is None) and found not in present:
                return found
            names -= stored
        return None

    def _take(self, cls: type, node: ClassNode) -> None:
        """Load the class of ``node`` into every facade ``cls`` inherits."""
        part = self.load_class(node)
        self.adopt(part)
        for facade in self._facades(cls):
            if node in self.order(facade) and part not in facade.__mro__:
                self.settle(facade, node)

    def _facades(self, cls: type) -> list[type]:
        """Return the facades in the order of ``cls``, itself included."""
        return [klass for klass in cls.__mro__ if klass in self.facades]

    def names(self, cls: type) -> set[str]:
        """Return the names the parts of ``cls`` store; none is loaded."""
        if not self._facades(cls):
            return set()
        order = self.order(cls)
        return set().union(
            *map(self.member_names, order), *map(self._special_names, order)
        )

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
                found = self.linearize(parts)
            with self.lock:
                self.orders[facade] = found
                for unread in self.unread.values() if parts else ():
                    unread.discard(facade)
        return found

    def resolve(self, cls: type, name: str) -> bool:
        """Load the class that ``cls`` inherits ``name`` from.

        A body may store a name only for the type checker. Its class does not
        have it once loaded, and the search goes on.

        Returns:
            Whether a class declares ``name``.

        """
        if not self._facades(cls):
            return False
        self.hook(cls)
        if any(name in vars(klass) for klass in cls.__mro__):
            # The hook or another thread stored it since Python looked.
            return True
        special = name.startswith("__") and name.endswith("__")
        stored = self._special_names if special else self.member_names
        for node in self.order(cls):
            if name in stored(node):
                self._take(cls, node)
                if name in stored(node):
                    return True
        return False

    def chain(self, cls: type) -> list[type]:
        """Return the ``__mro__`` of a class that inherits a facade.

        A facade shows exactly the classes it settled, so one its own facade
        part gains waits for ``settle``. Any other class merges its bases, and
        follows its declared order once decoded. The replaceable base ends it.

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
                    if self._native(klass) and klass not in bases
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

    def adopt(self, part: type) -> None:
        """Make a loaded class a real base of every facade that inherits it.

        A facade that cannot take it says so to its own readers: whoever
        imports the part asked nothing of that facade.
        """
        node = self.node(part)
        with self.lock:
            unread = [
                facade
                for key, facades in self.unread.items()
                if key == part.__name__ or f"{node[0]}.".startswith(f"{key}.")
                for facade in facades
            ]
        for facade in unread:
            with suppress(Exception):
                self.order(facade)
        importing = self._importing((node,))
        with self.lock:
            affected = [
                facade
                for facade in self.facades
                if (facade in self.waiting and not importing)
                or (node in self.orders.get(facade, ()) and part not in facade.__mro__)
            ]
        for facade in affected:
            with suppress(Exception):
                self.settle(facade)

    def settle(self, facade: type, owner: ClassNode | None = None) -> None:
        """Give ``facade`` its loaded classes as bases, in declared C3 order.

        A loaded class whose name an unloaded one hides would answer in its
        place, so the hiding class is loaded first. While a package is still
        importing, only ``owner``, which is being read, may load it: a part
        that imports another one would close a cycle the sources do not have.
        """
        order = self.order(facade)
        for node in order:
            self.member_names(node)
        importing = self._importing(order)
        loaded: list[type] = []
        while (cause := self._bind(facade, owner, importing=importing)) is not None:
            # Another thread may hold the module lock: import outside ours.
            loaded.append(self.load_class(cause))
        for part in loaded:
            self.adopt(part)
        if any("__init_subclass__" in vars(base) for base in facade.__mro__[1:-2]):
            self.hook(facade)
        if importing:
            self.waiting.add(facade)
            return
        self.waiting.discard(facade)
        heirs = [facade]
        while heirs:
            heir = heirs.pop()
            self._complete_new(heir)
            self._follow_super(heir)
            heirs.extend(type.__subclasses__(heir))

    def _bind(
        self, facade: type, owner: ClassNode | None, *, importing: bool
    ) -> ClassNode | None:
        """Give ``facade`` the loaded classes that nothing hides.

        Returns:
            The class to load before the others can join, if any may load now.

        """
        order = self.order(facade)
        with self.lock:
            live = {node: found for node in order if (found := self.loaded(node))}
            hidden = self._hidden(order, live)
            cause = hidden.get(owner) if owner else None
            if cause and self._running(cause[0].__eq__):
                # Its import, further up this thread, settles the facade.
                cause = None
            if cause is None and hidden and not importing:
                cause = next(iter(hidden.values()))
            if cause is None:
                present = set(facade.__bases__)
                bases = [
                    klass
                    for node, klass in live.items()
                    if klass in present or node not in hidden
                ]
                if set(bases) - present:
                    self._rebase(facade, bases)
        return cause

    @staticmethod
    def _rebase(facade: type, bases: Sequence[type]) -> None:
        """Give ``facade`` its loaded bases.

        Raises:
            ImportError: If a part can be no base of a facade: it has slots, a
                builtin base or a metaclass of its own.

        """
        refused = f"a part cannot be a base of {facade.__qualname__}"
        foreign = [base for base in bases if not issubclass(type(facade), type(base))]
        if foreign:
            msg = f"{refused}: metaclass conflict with {foreign[0].__qualname__}"
            raise ImportError(msg, name=facade.__module__)
        try:
            # First, so the layout never depends on which part came first.
            facade.__bases__ = (FlextLazyNamespace, *bases)
        except TypeError as exc:
            msg = f"{refused}: {exc}"
            raise ImportError(msg, name=facade.__module__) from exc
        if issubclass(facade, Generic):
            # A facade takes no type parameter of its parts.
            vars(Generic)["__init_subclass__"].__get__(None, facade)()

    def _importing(self, order: Iterable[ClassNode]) -> bool:
        """Return whether this thread is executing a module of these packages."""
        roots = {name.partition(".")[0] for name, _ in order}
        return self._running(lambda name: name.partition(".")[0] in roots)

    @staticmethod
    def _running(wanted: Callable[[str], bool]) -> bool:
        """Return whether this thread is executing a module ``wanted`` accepts."""
        frame = inspect.currentframe()
        while frame is not None:
            if frame.f_code.co_name == "<module>" and wanted(
                str(frame.f_globals.get("__name__"))
            ):
                return True
            frame = frame.f_back
        return False

    def _hidden(
        self, order: Sequence[ClassNode], live: Mapping[ClassNode, type]
    ) -> dict[ClassNode, ClassNode]:
        """Return each loaded class that must wait, with the unloaded cause.

        A class waits while an unloaded one hides its names or answers its
        ``super``, and so does every class that inherits it, reads it through
        ``super`` or whose names it hides in turn. One that stores ``__new__``
        makes instances without asking, so it waits for every special method.
        """
        special = next(
            (n for n in order if n not in live and self._special_names(n)), None
        )
        hidden = (
            {n: special for n in live if "__new__" in self._special_names(n)}
            if special
            else {}
        )
        ready = live.keys() - hidden.keys()

        def hide(node: ClassNode, cause: ClassNode) -> None:
            hidden[node] = cause
            ready.discard(node)

        inherited = {node: [*map(self.node, live[node].__mro__)] for node in live}
        while True:
            known = len(hidden)
            # ``super`` and inheritance point at later classes: walk backwards.
            for index, node in reversed([*enumerate(order)]):
                if node not in ready:
                    continue
                cause = next(
                    (hidden[base] for base in inherited[node] if base in hidden), None
                ) or self._next_read(node, order[index + 1 :], ready)
                if cause is not None:
                    hide(node, hidden.get(cause, cause))
            absent: dict[str, ClassNode] = {}
            for node in order:
                stored = self.member_names(node)
                if node in ready:
                    cause = next(
                        (absent[name] for name in stored if name in absent), None
                    )
                    if cause is None:
                        continue
                    hide(node, cause)
                absent.update(dict.fromkeys(stored, hidden.get(node, node)))
            if len(hidden) == known:
                return hidden

    def linearize(self, parts: Sequence[ClassNode]) -> tuple[ClassNode, ...]:
        """Return the C3 order of the published ``parts`` without importing one.

        Returns:
            The classes in resolution order.

        Raises:
            ImportError: If a part is no class or its bases cannot be decoded.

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
                    for item in chains[node]:
                        # The same statement is refused before it is loaded.
                        if item[1] in self._module_classes(item[0]):
                            self._base_nodes(item)
                else:
                    bases = self._base_nodes(node)
                    chains[node] = [
                        node,
                        *self.c3_merge([*(chain(base) for base in bases), bases]),
                    ]
            return chains[node]

        try:
            nodes = [self.part_module(part) for part in parts]
            return tuple(self.c3_merge([*(chain(node) for node in nodes), nodes]))
        except (TypeError, LookupError, AttributeError) as exc:
            msg = f"inheritance order of {tuple(parts)!r} cannot be decoded: {exc}"
            raise ImportError(msg) from exc

    def _base_nodes(self, node: ClassNode) -> list[ClassNode]:
        """Return the bases of ``node``; a nested facade answers its own parts.

        Returns:
            The base classes in declared order, builtins left out.

        Raises:
            TypeError: If a base is not a dotted name and ``node`` is no facade.
            AttributeError: If the code names ``node`` not once and it is none.

        """
        parts: tuple[ClassNode, ...] | None = None
        try:
            paths = self._class_bases(*node)
        except (TypeError, AttributeError):
            # Only a facade passes a metaclass, or is declared once more for the
            # type checker; its module imports no part.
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
        if self._native(cls) or cls is FlextLazyNamespace:
            return []
        partial = any(klass in self.facades for klass in cls.__mro__)
        chain = [
            klass
            for klass in ((cls,) if partial else cls.__mro__)
            if not self._native(klass)
        ]
        for klass in chain:
            node = self.node(klass)
            self.live[node] = klass
        nodes = [self.node(klass) for klass in chain]
        return [*nodes, *self.order(cls)] if partial else nodes

    @staticmethod
    def _native(klass: type) -> bool:
        """Return whether ``klass`` comes with the parts and is none itself.

        Python adds ``Generic`` to a class with type parameters and accepts it
        as a base of no other one.
        """
        return klass is Generic or klass.__module__ == builtins.__name__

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
            The class statement that defines the base, or ``None`` for a builtin
            and for ``Generic``. A name bound in any other way is read live.

        """
        head, *path = base
        scope = qualname.rpartition(".")[0]
        classes = self._module_classes(module_path)
        for name in (f"{scope}.{head}" if scope else "", head):
            if name in classes and name != qualname:
                return module_path, ".".join((name, *path))
        route = self._import_route(module_path, head)
        if (
            route is None
            and not path
            and isinstance(getattr(builtins, head, None), type)
        ):
            return None
        module, name = route or (module_path, head)
        if self._is_package(module) and name in vars(self.load(module)).get(
            "_LAZY_IMPORTS", {}
        ):
            module, name = self.part_module((module, name))
        found = self._declared(module, ".".join((name, *path)))
        return None if found == (Generic.__module__, Generic.__qualname__) else found

    def member_names(self, node: ClassNode) -> frozenset[str]:
        """Return the names the class body of ``node`` stores.

        Returns:
            The non-dunder member names.

        """
        if node not in self.members:
            live = self.live.get(node)
            self._learn(
                node, self._class_members(*node) if live is None else vars(live)
            )
        return self.members[node]

    def _special_names(self, node: ClassNode) -> frozenset[str]:
        """Return the special methods the class body of ``node`` stores."""
        self.member_names(node)
        return self.specials[node]

    def _learn(self, node: ClassNode, stored: Iterable[str]) -> None:
        """Keep the names the class of ``node`` stores, special methods apart."""
        members = self.public_names(stored)
        self.specials[node] = frozenset(stored).difference(members, PLAIN)
        self.members[node] = members

    def _super_reads(self, node: ClassNode) -> frozenset[str] | None:
        """Return the names a class reads through ``super``; ``None`` is any."""
        live = self.loaded(node)
        if live is None:
            return frozenset()
        if live not in self.supers:
            self.supers[live] = self._super_names(self._functions(live))
        return self.supers[live]

    def _functions(self, klass: type) -> Iterable[CodeType]:
        """Yield the code of the functions a class declares, wrapped ones too."""
        with suppress(ImportError):
            statement = self._module_classes(klass.__module__).get(klass.__qualname__)
            for const in statement[0].co_consts if statement else ():
                if isinstance(const, CodeType):
                    yield const
        for value in vars(klass).values():
            found: tuple[object, ...] = (value,)
            if isinstance(value, property):
                found = value.fget, value.fset, value.fdel
            elif isinstance(value, classmethod | staticmethod):
                found = (value.__func__,)
            for item in found:
                function = item
                while isinstance(function, FunctionType):
                    yield function.__code__
                    function = vars(function).get("__wrapped__")

    def node(self, klass: type) -> ClassNode:
        """Return the module and qualified name of ``klass``.

        A second class under a name another one holds (a local class, a dynamic
        one) gets a name of its own, so the two never share their members.
        """
        plain = klass.__module__, klass.__qualname__
        bound = self._bound(plain)
        if bound is klass:
            return plain
        with self.lock:
            found = self.nodes.get(klass)
            if found is None:
                taken = bound is not None or self.live.get(plain) is not None
                name = f"{plain[1]}#{next(self.serial)}" if taken else plain[1]
                found = plain[0], name
                self.nodes[klass] = found
                self.live[found] = klass
                self._forget(found)
                finalize(klass, self._forget, found)
            return found

    def _forget(self, node: ClassNode) -> None:
        """Drop what is known of a class no module holds."""
        self.members.pop(node, None)
        self.specials.pop(node, None)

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
        if self._bound(node) is found:
            self._learn(node, vars(found))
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
        mcs,
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, object],
        **options: object,
    ) -> type:
        """Give a class without bases the replaceable facade base.

        Returns:
            The created class.

        """
        root = globals().get("FlextLazyNamespace")
        for base in bases:
            lazy.hook(base)
        return super().__new__(
            mcs,
            name,
            bases or (() if root is None else (root,)),
            namespace,
            **options,
        )

    def __init__(cls, *args: object, **kwargs: object) -> None:
        """Keep native lookup order when another base follows a facade."""
        super().__init__(*args, **kwargs)
        try:
            lazy.compose(cls)
        except BaseException:
            # A class nobody got must not order the bases of its facades.
            with suppress(TypeError):
                cls.__bases__ = (FlextLazyNamespace,)
            raise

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

    def _lazy_asking(cls) -> frozenset[type]:
        """Return the classes whose attribute hooks ask ``cls`` for a name first.

        Asking loads the part that declares it. A metaclass that knows another
        such class adds it.
        """
        return frozenset({FlextLazyNamespace, object})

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
        if lazy.resolve(cls, name):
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
            first = cls.__new__ is FlextLazyNamespace.__new__
            lazy.complete(cls)
            if first and cls.__new__ is not FlextLazyNamespace.__new__:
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
            lazy.resolve(type(self), name)
            return object.__getattribute__(self, name)

        def __setattr__(self, name: str, value: object) -> None:
            """Assign through the property a part may declare."""
            lazy.resolve(type(self), name)
            object.__setattr__(self, name, value)

        def __delattr__(self, name: str) -> None:
            """Delete through the property a part may declare."""
            lazy.resolve(type(self), name)
            object.__delattr__(self, name)


def lazy_namespace(facade: type, parts: Sequence[ClassNode]) -> None:
    """Declare the parts ``facade`` inherits, in MRO order."""
    lazy.declare(facade, parts)


__all__: list[str] = [
    "FlextLazy",
    "FlextLazyNamespace",
    "FlextLazyNamespaceMeta",
    "lazy_namespace",
]
