"""Domain service base class for FLEXT applications.

`FlextService[TDomainResult]` supplies validation, dependency injection, and
railway-style result handling for domain services. It relies on structural
typing to satisfy `p.Service` and provides a clean service lifecycle.

Service contract (ADR-019):

- A dependency is a port: a field typed ``t.Port[p.X]``, where ``p.X`` is a
  ``@runtime_checkable`` Protocol, declared with
  ``m.Field(exclude=True, description=...)``. Pydantic validates the value with
  ``isinstance`` on construction and on assignment, and the port never enters
  the JSON Schema. The annotation also resolves aliases, generic origins and
  concrete classes; generic arguments are not recursively validated. Pydantic
  rejects a Protocol that is not runtime-checkable.
- The declared composition site injects each service with its adapters.
  Transport routes construct only their owning service and its required
  ports; ``api.py`` aggregates services for consumers that need the aggregate.
  A service never reads a global to find a collaborator; settings reach it
  through the runtime its base declares.
- A failure leaves as ``p.Result`` carrying its exception and metadata.
  ``unwrap()`` re-raises that exception with available result context in a
  JSON exception note. Without a carried exception, it raises ``RuntimeError``.

Singleton kernel (mirrors `FlextSettings`):

- per-class `_instance` ClassVar with thread-safe lock,
- `fetch_global()` — return the per-class shared singleton, built with no
  arguments, so it serves only services without ports; a service with a
  required port raises ``ValidationError`` there,
- `reset_for_testing()` — drop the singleton slot for test isolation.

Per-project `Flext<X>ServiceBase` MUST inherit `fetch_global` /
`reset_for_testing` from this root rather than redeclaring them
(ENFORCE-057 rejects per-project singleton hand-rolling).

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import threading
from collections.abc import MutableSequence
from types import NoneType, UnionType
from typing import TYPE_CHECKING, ClassVar, get_args, get_origin, is_protocol, override

import flext_core
from flext_core import m, p, t, x

if TYPE_CHECKING:
    from typing import Self, Unpack


class FlextService[TDomainResult = p.Base](x):
    """Base class for domain services in FLEXT applications.

    Concrete services inherit settings, container, context and logger access
    from the ``x`` mixins and may act as thread-safe per-class singletons.
    ``TDomainResult`` fixes the result payload type the service returns.
    """

    model_config: ClassVar[t.ConfigDict] = m.ConfigDict(
        strict=True,
        extra="forbid",
        validate_by_name=True,
        validate_by_alias=True,
        validate_assignment=True,
    )

    _lock: ClassVar[threading.RLock] = threading.RLock()
    _instance: ClassVar[p.Base | None] = None

    def __init_subclass__(cls, **kwargs: Unpack[t.ConfigDict]) -> None:
        """Inject a per-class singleton slot for every concrete subclass."""
        super().__init_subclass__(**kwargs)
        cls._instance = None

    @classmethod
    @override
    def __pydantic_on_complete__(cls) -> None:
        """Reject a port whose type ``isinstance`` cannot validate.

        Raises:
            TypeError: If ``member is not NoneType and (not is_protocol(member))``.

        """
        super().__pydantic_on_complete__()
        for name, field in cls.model_fields.items():
            if get_origin(field.annotation) is not t.Port:
                continue
            (declared,) = get_args(field.annotation)
            members = (
                get_args(declared) if isinstance(declared, UnionType) else (declared,)
            )
            for member in members:
                origin = get_origin(member) or member
                if origin is NoneType:
                    continue
                if is_protocol(origin) and not getattr(
                    origin, "_is_runtime_protocol", False
                ):
                    msg = flext_core.c.ERR_SERVICE_PORT_TYPE.format(
                        service=cls.__name__,
                        field=name,
                        port_type=member,
                    )
                    raise TypeError(msg)

    @classmethod
    def fetch_global(cls) -> Self:
        """Return the per-class shared singleton.

        Mirrors `FlextSettings.fetch_global` so consumers have a single
        canonical accessor across services and settings (§3.5).

        Returns:
            The per-class shared singleton.

        """
        with cls._lock:
            instance = cls._instance
            if isinstance(instance, cls):
                return instance
            created = cls()
            cls._instance = created
            return created

    @classmethod
    def reset_for_testing(cls) -> None:
        """Drop the per-class singleton slot for test isolation."""
        with cls._lock:
            cls._instance = None

    @classmethod
    def with_settings(cls, settings: p.Settings) -> Self:
        """Return an isolated service snapshot with one runtime settings clone.

        Uses the structural `m.Settings.clone()` contract already consumed by the
        runtime bootstrap path so callers can inject a settings snapshot without
        coupling this service kernel to `FlextSettings`.

        Returns:
            An isolated service snapshot with one runtime settings clone.

        """
        return cls(runtime_settings=settings.clone())

    def execute(self) -> p.Result[TDomainResult]:
        """Execute the service domain logic.

        Concrete services must override this method with their typed runtime result.
        """
        msg = f"{type(self).__name__}.execute() must be implemented"
        raise NotImplementedError(msg)


s = FlextService
__all__: MutableSequence[str] = ["FlextService", "s"]
