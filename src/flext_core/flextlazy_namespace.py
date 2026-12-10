"""Lazy class namespaces resolved from declared class-body parts.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import pydantic

if TYPE_CHECKING:
    from flext_core.lazy import FlextLazy

ModelMetaclass = type(pydantic.BaseModel)
"""Pydantic's model metaclass, read from its public ``BaseModel``."""


LAZY_STATE: dict[str, FlextLazy] = {}
"""Lazy-export owner under ``"loader"``, bound by ``flext_core.lazy``."""

_ORDERS: dict[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...] | None] = {}


def _part_class(lazy: FlextLazy, module_path: str, qualname: str) -> type:
    """Import the class one lazy part names.

    Returns:
        The class at ``module_path`` and dotted ``qualname``.

    Raises:
        TypeError: When the part does not name a class.

    """
    real: object = lazy.load(module_path)
    for segment in qualname.split("."):
        real = getattr(real, segment)
    if not isinstance(real, type):
        msg = f"lazy part {module_path}.{qualname} is not a class"
        raise TypeError(msg)
    return real


def _declaring_class(
    lazy: FlextLazy, parts: tuple[tuple[str, str], ...], name: str
) -> type | None:
    """Import the class that ``class X(*parts)`` resolves ``name`` from.

    The C3 order is decoded without import; the first class whose live body
    stores ``name`` is imported. Parts with an undecodable base are imported
    and merged by their real ``__mro__``.

    Returns:
        The declaring class, or ``None`` when no class stores ``name``.

    """
    if parts not in _ORDERS:
        _ORDERS[parts] = lazy.class_linearization(parts)
    order = _ORDERS[parts]
    if order is None:
        classes = [_part_class(lazy, *part) for part in parts]
        mro = lazy.c3_merge([*(klass.__mro__ for klass in classes), classes])
        return next((klass for klass in mro if name in vars(klass)), None)
    for node in order:
        if name in lazy.class_members(*node):
            klass = _part_class(lazy, *node)
            if name in vars(klass):
                return klass
    return None


def _descendants(cls: type) -> list[type]:
    """Return every transitive subclass of ``cls``.

    Returns:
        The subclasses, nearest first.

    """
    found: list[type] = []
    pending = list(cls.__subclasses__())
    while pending:
        sub = pending.pop(0)
        if sub not in found:
            found.append(sub)
            pending.extend(sub.__subclasses__())
    return found


_BOUND = "__lazy_bound__"
_MISSES = "__lazy_misses__"
_CACHE = "__lazy_cache__"


def lazy_invalidate(cls: type) -> None:
    """Clear cached answers and misses affected by declaring ``cls`` parts."""
    descendants = (cls, *_descendants(cls))
    for owner in (cls, *cls.__mro__[1:], *descendants):
        for name in vars(owner).get(_BOUND, ()):
            if name in vars(owner):
                delattr(owner, name)
        if _BOUND in vars(owner):
            setattr(owner, _BOUND, set())
    for owner in descendants:
        setattr(owner, _MISSES, set())
        if _CACHE in vars(owner):
            setattr(owner, _CACHE, {})


class FlextLazyMissError(AttributeError):
    """No declared lazy part stores the name (distinct from a failing part)."""


def lazy_lookup(cls: type, name: str) -> object:
    """Return the raw class-body value ``name`` resolves to for ``cls``.

    The value is bound on the declaring owner unless a subclass declares its
    own parts, which must keep the right to override it. Attribute failures
    while resolving a part become import failures with their original cause.

    Returns:
        The value as the declaring class body stores it (descriptors unbound).

    Raises:
        FlextLazyMissError: When no declared part stores ``name``.
        ImportError: When resolving a declared part raises ``AttributeError``.

    """
    misses: set[str] = vars(cls).get(_MISSES, set())
    lazy = LAZY_STATE.get("loader")
    dunder = name.startswith("__") and name.endswith("__")
    if dunder or name in misses or lazy is None:
        raise FlextLazyMissError(name)
    cache: dict[str, object] = vars(cls).get(_CACHE, {})
    if name in cache:
        return cache[name]
    for owner in cls.__mro__:
        parts: tuple[tuple[str, str], ...] = vars(owner).get("__lazy_parts__", ())
        try:
            klass = _declaring_class(lazy, parts, name) if parts else None
        except AttributeError as exc:
            msg = (
                f"lazy namespace {cls.__module__}.{cls.__qualname__} "
                f"could not resolve {name!r} from parts {parts!r}"
            )
            raise ImportError(msg) from exc
        if klass is None:
            continue
        value = vars(klass)[name]
        cache: dict[str, object] = vars(cls).get(_CACHE, {})
        cache[name] = value
        if _CACHE not in vars(cls):
            setattr(cls, _CACHE, cache)
        # Bind on the declaring owner only when no descendant declares parts,
        # so a subclass keeps the right to resolve its own (finding 1 keeps
        # the per-class cache above to avoid the O(n^2) re-walk).
        if not any("__lazy_parts__" in vars(sub) for sub in _descendants(owner)):
            setattr(owner, name, value)
            setattr(owner, _BOUND, {*vars(owner).get(_BOUND, ()), name})
        return value
    setattr(cls, _MISSES, {*misses, name})
    raise FlextLazyMissError(name)


def lazy_bind(value: object, instance: object, owner: type) -> object:
    """Apply the descriptor protocol to a raw class-body value.

    Returns:
        ``value`` bound to ``instance`` (or to ``owner`` when it is ``None``).

    """
    getter = getattr(type(value), "__get__", None)
    return value if getter is None else getter(value, instance, owner)


class FlextLazyNamespaceMeta(type):
    """Metaclass resolving missing class attributes from declared lazy parts."""

    @override
    def __setattr__(cls, name: str, value: object) -> None:
        """Transfer ownership of an explicitly assigned member to the caller."""
        super().__setattr__(name, value)
        bound: set[str] | None = vars(cls).get(_BOUND)
        if bound is not None and name in bound:
            super().__setattr__(_BOUND, bound - {name})

    def __getattr__(cls, name: str) -> object:
        """Resolve ``name`` from the class the parts' C3 order reaches first.

        Returns:
            The class attribute.

        """
        return lazy_bind(lazy_lookup(cls, name), None, cls)


class FlextModelMeta(ModelMetaclass, FlextLazyNamespaceMeta):
    """Pydantic model metaclass with lazy namespace resolution."""

    __hash__ = type.__hash__
    """Model classes hash by identity like every class (``lru_cache`` keys)."""

    if not TYPE_CHECKING:

        def __init__(cls, *args: object, **kwargs: object) -> None:
            """Open lazy lookup once pydantic has finished building the class.

            ``__new__`` stays pydantic's own: a wrapping frame would hide the
            caller's namespace that pydantic reads to resolve local models.
            """
            super().__init__(*args, **kwargs)
            type.__setattr__(cls, "__lazy_ready__", True)

        def __getattr__(cls, name: str) -> object:
            """Resolve pydantic's private attributes first, then lazy parts.

            Returns:
                The resolved class attribute.

            Raises:
                AttributeError: While the class is still being built.

            """
            try:
                return ModelMetaclass.__getattr__(cls, name)
            except AttributeError:
                if "__lazy_ready__" not in vars(cls):
                    raise
                return FlextLazyNamespaceMeta.__getattr__(cls, name)


__all__ = ("FlextLazyNamespaceMeta", "FlextModelMeta")
