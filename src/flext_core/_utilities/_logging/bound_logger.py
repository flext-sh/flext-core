"""Stateful bound-logger handed out by the logging family facade.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import flext_core
from flext_core import p, t
from flext_core._utilities._logging import (
    FlextUtilitiesLoggingContextBinding,
    FlextUtilitiesLoggingExceptionInfo,
    FlextUtilitiesLoggingLevels,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Self


if TYPE_CHECKING:
    from flext_core._utilities._logging import FlextUtilitiesLoggingEntrypoints


class FlextUtilitiesLoggingBoundLogger(
    FlextUtilitiesLoggingContextBinding,
    FlextUtilitiesLoggingExceptionInfo,
    FlextUtilitiesLoggingLevels,
):
    """Context-aware bound logger instance handed out by the logging facade.

    Composed via MRO from the context binding and the level/exception parts it
    calls. Each instance owns one logger name and its structlog binding. The
    owning facade is injected (ADR-028 D1: a family module never imports its
    own root facade).
    """

    def __init__(
        self,
        name: str,
        *,
        owner: type[FlextUtilitiesLoggingEntrypoints],
        context: Mapping[str, t.JsonPayload | None] | None = None,
        runtime_settings: p.LoggingSettings | None = None,
        native_logger: p.NativeLoggingWrapper | None = None,
    ) -> None:
        """Initialize the bound logger with name and optional context.

        Raises:
            ValueError: If logger name is required.

        """
        super().__init__()
        self._owner = owner
        self._scoped_settings = runtime_settings
        if not name:
            msg = "logger name is required"
            raise ValueError(msg)
        resolved_name = name
        self.name = resolved_name
        resolved_context: t.MutableJsonMapping = {}
        if context is not None:
            resolved_context = dict(
                self._owner.to_container_context({
                    key: value for key, value in context.items() if value is not None
                }),
            )
        if runtime_settings is not None:
            service_name = getattr(
                runtime_settings, flext_core.c.ContextKey.SERVICE_NAME, None
            )
            service_version = getattr(
                runtime_settings, flext_core.c.ContextKey.SERVICE_VERSION, None
            )
            correlation_id = getattr(
                runtime_settings, flext_core.c.ContextKey.CORRELATION_ID, None
            )
            if isinstance(service_name, str) and service_name:
                resolved_context[flext_core.c.ContextKey.SERVICE_NAME] = service_name
            if isinstance(service_version, str) and service_version:
                resolved_context[flext_core.c.ContextKey.SERVICE_VERSION] = (
                    service_version
                )
            if isinstance(correlation_id, str) and correlation_id:
                resolved_context[flext_core.c.ContextKey.CORRELATION_ID] = (
                    correlation_id
                )
        resolved_context.setdefault(flext_core.c.ContextKey.LOGGER_NAME, name)
        if native_logger is not None:
            self._native = native_logger.bind(**resolved_context)
        else:
            self._native = self._owner.structlog().wrap_logger(
                None,
                processors=None,
                wrapper_class=None,
                context_class=None,
                logger_factory_args=(name,),
                cache_logger_on_first_use=False,
                **resolved_context,
            )

    def __call__(self) -> Self:
        """Return this logger for native factory-style DI registration."""
        return self

    @property
    def _context(self) -> p.LoggingContext:
        """Context mapping for BindableLogger protocol compliance."""
        context: p.LoggingContext = self._owner.structlog().get_context(self._native)
        return context

    @property
    def logger(self) -> p.NativeLoggingWrapper:
        """Native lazy composition, including the latest factory and processors."""
        if self._scoped_settings is None:
            self._owner.ensure_structlog_configured()
        return self._native

    def _with_native(self, native_logger: p.NativeLoggingWrapper) -> Self:
        """Return a copy of this logger over another native binding."""
        return self.__class__(
            self.name,
            owner=self._owner,
            context=self._owner.structlog().get_context(native_logger),
            runtime_settings=self._scoped_settings,
            native_logger=native_logger if self._scoped_settings is not None else None,
        )

    def bind(self, **context: t.JsonPayload) -> Self:
        """Return a new logger with additional native bound context."""
        return self._with_native(self.logger.bind(**context))

    def new(self, **context: t.JsonPayload) -> Self:
        """Replace bound context without mutating this logger.

        Returns:
            A logger bound to the replacement context.

        """
        return self.__class__(
            self.name,
            owner=self._owner,
            context=context,
            runtime_settings=self._scoped_settings,
            # structlog's native ``new()`` clears this logger's context in
            # place; a copy without the current keys keeps this one intact.
            native_logger=(
                self.logger.try_unbind(*self._context)
                if self._scoped_settings is not None
                else None
            ),
        )

    def exception(self, msg: str, *args: p.LogValue, **kw: p.LogValue) -> p.LogResult:
        """Emit native exception context and preserve selected failures.

        Returns:
            The native logging result.

        """
        if args and isinstance(args[0], BaseException):
            kw["exception"], args = args[0], args[1:]
        kw.setdefault("exc_info", True)
        return self._log(flext_core.c.LogLevel.ERROR, msg, *args, **kw)

    def build_exception_context(
        self,
        *,
        exception: BaseException | None,
        exc_info: bool,
        context: Mapping[str, t.JsonPayload | Exception],
    ) -> p.LoggingEvent:
        """Adapt causal data to native exc_info without formatting a stack.

        Returns:
            The event with its original causal data.

        """
        result: p.LoggingEvent = {
            k: self._owner.to_container_value(v) for k, v in context.items()
        }
        if exception is not None:
            result["exception_type"] = exception.__class__.__name__
            result["exception_message"] = flext_core.e.error_text(exception)
        if exception is not None or exc_info:
            result["exc_info"] = exception if exception is not None else exc_info
        return result

    def unbind(self, *keys: str, safe: bool = False) -> Self:
        """Return a native binding without the selected keys."""
        return self._with_native(
            self.logger.try_unbind(*keys) if safe else self.logger.unbind(*keys)
        )

    def try_unbind(self, *keys: str) -> Self:
        """Unbind keys while ignoring missing values.

        Returns:
            A logger without the selected context keys.

        """
        return self.unbind(*keys, safe=True)

    def warning(self, msg: str, *args: p.LogValue, **kw: p.LogValue) -> p.LogResult:
        """Emit WARNING through the native pipeline.

        Returns:
            The native logging result.

        """
        return self._log(flext_core.c.LogLevel.WARNING, msg, *args, **kw)

    def _log(
        self,
        level: t.LogLevel | str,
        event: str,
        *args: t.LogPositionalValue[p.BaseModel],
        **context: p.LogValue,
    ) -> p.LogResult:
        """Emit once, preserving original business identity and saved traceback.

        Returns:
            A successful logging result after native emission.

        """
        exception = context.get("exception")
        exc_info = context.get("exc_info", False)
        business_info = self.resolve_logging_exception_info(value=True)
        try:
            selected_info = self.resolve_logging_exception_info(
                exception if isinstance(exception, BaseException) else exc_info
            )
            if selected_info is not None:
                business_info = selected_info
            self._emit_native(level, event, args, context, selected_info)
        except BaseException as logging_error:
            if business_info is not None and business_info[1] is not logging_error:
                business_error = business_info[1]
                business_error.add_note(
                    f"Logging also failed: {type(logging_error).__name__}"
                )
                raise business_error.with_traceback(
                    business_info[2]
                ) from business_error.__cause__
            raise
        return flext_core.r[bool].ok(value=True)

    def _emit_native(
        self,
        level: t.LogLevel | str,
        event: str,
        args: tuple[t.LogPositionalValue[p.BaseModel], ...],
        context: Mapping[str, p.LogValue],
        selected_info: t.LoggingExceptionInfo | None,
    ) -> None:
        """Prepare one event and emit it through the native pipeline."""
        level_str = logging.getLevelName(self.level_number(level)).lower()
        native_context: p.LoggingEvent = dict(
            self._owner.to_container_context({
                key: value
                for key, value in context.items()
                if key not in {"exc_info", "exception"}
            })
        )
        if selected_info is not None:
            native_context["exc_info"] = selected_info
        if args:
            native_context["positional_args"] = tuple(
                flext_core.e.error_text(arg)
                if isinstance(arg, flext_core.c.ValidationError)
                else arg
                for arg in args
            )
        getattr(self.logger, level_str)(event, **native_context)

    def critical(self, msg: str, *args: p.LogValue, **kw: p.LogValue) -> p.LogResult:
        """Emit CRITICAL through the native pipeline.

        Returns:
            The native logging result.

        """
        return self._log(flext_core.c.LogLevel.CRITICAL, msg, *args, **kw)

    def debug(self, msg: str, *args: p.LogValue, **kw: p.LogValue) -> p.LogResult:
        """Emit DEBUG through the native pipeline.

        Returns:
            The native logging result.

        """
        return self._log(flext_core.c.LogLevel.DEBUG, msg, *args, **kw)

    def error(self, msg: str, *args: p.LogValue, **kw: p.LogValue) -> p.LogResult:
        """Emit ERROR through the native pipeline.

        Returns:
            The native logging result.

        """
        return self._log(flext_core.c.LogLevel.ERROR, msg, *args, **kw)

    def info(
        self,
        msg: str,
        *args: t.LogPositionalValue[p.BaseModel],
        **kw: p.LogValue,
    ) -> p.LogResult:
        """Emit ordinary INFO through the native pipeline.

        Returns:
            The native logging result.

        """
        return self._log(flext_core.c.LogLevel.INFO, msg, *args, **kw)

    def log(
        self,
        level: str,
        message: str,
        *args: p.LogValue,
        **context: p.LogValue,
    ) -> p.LogResult:
        """Emit at the requested standard severity.

        Returns:
            The native logging result.

        """
        return self._log(level, message, *args, **context)

    def trace(
        self,
        message: str,
        *args: p.LogValue,
        **kwargs: p.LogValue,
    ) -> p.LogResult:
        """Emit opt-in high-volume diagnostics at DEBUG.

        Returns:
            The logging result, including disabled-trace success.

        """
        selected = self._scoped_settings or self._owner.logging_settings()
        if selected.trace:
            return self._log(flext_core.c.LogLevel.DEBUG, message, *args, **kwargs)
        return flext_core.r[bool].ok(value=True)


__all__: t.StrTuple = ("FlextUtilitiesLoggingBoundLogger",)
