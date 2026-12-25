"""Native logging context binding and scoped ownership.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from types import MappingProxyType
from typing import TYPE_CHECKING

from typing_extensions import TypeForm

import flext_core
from flext_core import _utilities, t
from flext_core._models import FlextModelsPydantic
from flext_core._utilities import _logging

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import ClassVar

    from flext_core import p


class FlextUtilitiesLoggingContextBinding:
    """Compose logging context through its native context-variable ownership."""

    _scope_keys: ClassVar[ContextVar[Mapping[str, frozenset[str]]]] = ContextVar(
        "flext_logging_scope_keys",
        default=MappingProxyType({}),
    )

    @classmethod
    @contextmanager
    def logging_scope(cls, scope: str, **context: t.JsonPayload) -> Generator[None]:
        """Restore previous correlation values and ownership even on failure.

        Yields:
            Control within the operation's native logging context.

        """
        structlog = _logging.FlextUtilitiesLoggingNative.native_logging
        scopes = cls._scope_keys.get()
        token = cls._scope_keys.set({
            **scopes,
            scope: scopes.get(scope, frozenset()) | context.keys(),
        })
        try:
            with structlog.contextvars.bound_contextvars(**context):
                yield
        finally:
            cls._scope_keys.reset(token)

    @classmethod
    def bind_context(cls, scope: str, **context: t.JsonPayload) -> p.Result[bool]:
        """Bind native context and record this context's scoped key ownership.

        Returns:
            Binding success or the context failure.

        """
        structlog = _logging.FlextUtilitiesLoggingNative.native_logging
        try:
            structlog.contextvars.bind_contextvars(**context)
            scopes = cls._scope_keys.get()
            cls._scope_keys.set({
                **scopes,
                scope: scopes.get(scope, frozenset()) | context.keys(),
            })
            return flext_core.r[bool].ok(value=True)
        except flext_core.c.CONTEXT_EXCEPTIONS as exc:
            return flext_core.e.fail_operation(
                f"{flext_core.c.LoggingOperation.BIND_CONTEXT} '{scope}'", exc
            )

    @classmethod
    def bind_global_context(cls, **context: t.JsonPayload) -> p.Result[bool]:
        """Bind values in the current native logging context.

        Returns:
            Binding success or the context failure.

        """
        structlog = _logging.FlextUtilitiesLoggingNative.native_logging
        try:
            structlog.contextvars.bind_contextvars(**context)
            return flext_core.r[bool].ok(value=True)
        except flext_core.c.CONTEXT_EXCEPTIONS as exc:
            return flext_core.e.fail_operation(
                flext_core.c.LoggingOperation.BIND_GLOBAL, exc
            )

    @classmethod
    def clear_global_context(cls) -> p.Result[bool]:
        """Clear this context's native values and scoped key ownership.

        Returns:
            Clearing success or the context failure.

        """
        structlog = _logging.FlextUtilitiesLoggingNative.native_logging
        try:
            structlog.contextvars.clear_contextvars()
            cls._scope_keys.set({})
            return flext_core.r[bool].ok(value=True)
        except flext_core.c.CONTEXT_EXCEPTIONS as exc:
            return flext_core.e.fail_operation(
                flext_core.c.LoggingOperation.CLEAR_GLOBAL, exc
            )

    @classmethod
    def clear_scope(cls, scope: str) -> p.Result[bool]:
        """Unbind the keys owned by this scope in the current context.

        Returns:
            Unbinding success or the context failure.

        """
        structlog = _logging.FlextUtilitiesLoggingNative.native_logging
        try:
            scopes = dict(cls._scope_keys.get())
            structlog.contextvars.unbind_contextvars(*scopes.pop(scope, ()))
            cls._scope_keys.set(scopes)
            return flext_core.r[bool].ok(value=True)
        except flext_core.c.CONTEXT_EXCEPTIONS as exc:
            return flext_core.e.fail_operation(
                f"{flext_core.c.LoggingOperation.CLEAR_SCOPE} '{scope}'", exc
            )

    @classmethod
    def unbind_global_context(cls, *keys: str) -> p.Result[bool]:
        """Unbind native keys and retire their scoped ownership.

        Returns:
            Unbinding success or the context failure.

        """
        structlog = _logging.FlextUtilitiesLoggingNative.native_logging
        try:
            structlog.contextvars.unbind_contextvars(*keys)
            cls._scope_keys.set({
                scope: owned.difference(keys)
                for scope, owned in cls._scope_keys.get().items()
            })
            return flext_core.r[bool].ok(value=True)
        except flext_core.c.CONTEXT_EXCEPTIONS as exc:
            return flext_core.e.fail_operation(
                flext_core.c.LoggingOperation.UNBIND_GLOBAL, exc
            )

    @staticmethod
    def to_container_value(
        value: p.LogValue | t.JsonValue,
    ) -> t.JsonValue:
        """Admit ordinary fields before canonical JSON normalization.

        Native exception triples belong to reserved ``exc_info`` and bypass
        this boundary in the bound logger's native emission path.

        Returns:
            The JSON-compatible logging value.

        """
        if isinstance(value, BaseException):
            return flext_core.e.error_text(value)
        if isinstance(value, tuple):
            admitted = FlextModelsPydantic.type_adapter(
                TypeForm(t.JsonPayload),
                config=flext_core.m.ArbitraryTypesModel.model_config,
            ).validate_python(list(value))
            return _utilities.FlextUtilitiesPydantic.normalize_to_json_value(admitted)
        return _utilities.FlextUtilitiesPydantic.normalize_to_json_value(value)

    @staticmethod
    def to_container_context(
        context: Mapping[str, p.LogValue | t.JsonValue],
    ) -> t.JsonMapping:
        """Serialize owned fields once before entering the native processor chain.

        Returns:
            The JSON-compatible context mapping.

        """
        return {
            key: FlextUtilitiesLoggingContextBinding.to_container_value(value)
            for key, value in context.items()
        }


__all__: list[str] = ["FlextUtilitiesLoggingContextBinding"]
