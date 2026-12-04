"""Lazy class namespaces resolved from declared class-body parts.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING, ClassVar

import pydantic

if TYPE_CHECKING:
    from flext_core.lazy import FlextLazy

ModelMetaclass = type(pydantic.BaseModel)
"""Pydantic's model metaclass, read from its public ``BaseModel``."""

BUILDING: ContextVar[int] = ContextVar("BUILDING", default=0)
"""Depth of class construction in progress; lazy lookup stays off while it runs."""


class FlextLazyNamespaceMeta(type):
    """Metaclass resolving missing class attributes from declared lazy parts."""

    _misses: ClassVar[set[tuple[int, str]]] = set()
    loader: ClassVar[FlextLazy | None] = None
    """Lazy-export owner bound by ``flext_core.lazy`` once its singleton exists."""

    def __getattr__(cls, name: str) -> object:
        """Resolve ``name`` from the first ``__lazy_parts__`` part declaring it.

        Returns:
            The class attribute after binding it on the declaring owner.

        Raises:
            AttributeError: When no declared part stores ``name``.

        """
        if (name.startswith("__") and name.endswith("__")) or BUILDING.get() > 0:
            raise AttributeError(name)
        key = (id(cls), name)
        if key in FlextLazyNamespaceMeta._misses:
            raise AttributeError(name)
        lazy = FlextLazyNamespaceMeta.loader
        if lazy is None:
            raise AttributeError(name)
        for owner in cls.__mro__:
            parts: tuple[tuple[str, str], ...] = vars(owner).get("__lazy_parts__", ())
            for module_path, qualname in parts:
                if name not in lazy.class_members(module_path, qualname):
                    continue
                for klass in FlextLazyNamespaceMeta._part_class(
                    lazy, module_path, qualname
                ).__mro__:
                    if name in vars(klass):
                        setattr(owner, name, vars(klass)[name])
                        return getattr(cls, name)
        FlextLazyNamespaceMeta._misses.add(key)
        raise AttributeError(name)

    @staticmethod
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


class FlextModelMeta(ModelMetaclass, FlextLazyNamespaceMeta):
    """Pydantic model metaclass with lazy namespace resolution."""

    __hash__ = type.__hash__
    """Model classes hash by identity like every class (``lru_cache`` keys)."""

    if not TYPE_CHECKING:

        def __new__(
            cls,
            name: str,
            bases: tuple[type, ...],
            namespace: dict[str, object],
            **kwargs: object,
        ) -> type:
            """Build the class with lazy lookup suspended during construction.

            Returns:
                The constructed model class.

            """
            tok = BUILDING.set(BUILDING.get() + 1)
            try:
                return super().__new__(cls, name, bases, namespace, **kwargs)
            finally:
                BUILDING.reset(tok)

        def __getattr__(cls, name: str) -> object:
            """Resolve pydantic's private attributes first, then lazy parts.

            Returns:
                The resolved class attribute.

            """
            try:
                return ModelMetaclass.__getattr__(cls, name)
            except AttributeError:
                return FlextLazyNamespaceMeta.__getattr__(cls, name)


__all__ = ("BUILDING", "FlextLazyNamespaceMeta", "FlextModelMeta")
