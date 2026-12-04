"""Lazy class namespaces resolved from declared class-body parts.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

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


class FlextLazyNamespaceMeta(type):
    """Metaclass resolving missing class attributes from declared lazy parts."""

    def __getattr__(cls, name: str) -> object:
        """Resolve ``name`` from the class the parts' C3 order reaches first.

        The value is bound on the declaring owner unless a subclass declares
        its own parts, which must keep the right to override it.

        Returns:
            The class attribute.

        Raises:
            AttributeError: When no declared part stores ``name``.

        """
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        misses: set[str] = vars(cls).get("__lazy_misses__", set())
        lazy = LAZY_STATE.get("loader")
        if name in misses or lazy is None:
            raise AttributeError(name)
        for owner in cls.__mro__:
            parts: tuple[tuple[str, str], ...] = vars(owner).get("__lazy_parts__", ())
            klass = _declaring_class(lazy, parts, name) if parts else None
            if klass is None:
                continue
            value = vars(klass)[name]
            if any("__lazy_parts__" in vars(sub) for sub in _descendants(owner)):
                getter = getattr(value, "__get__", None)
                return value if getter is None else getter(None, cls)
            setattr(owner, name, value)
            type.__setattr__(
                owner, "__lazy_bound__", {*vars(owner).get("__lazy_bound__", ()), name}
            )
            return getattr(cls, name)
        type.__setattr__(cls, "__lazy_misses__", {*misses, name})
        raise AttributeError(name)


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
