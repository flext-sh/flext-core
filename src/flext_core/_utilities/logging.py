# AUTO-GENERATED FILE — Regenerate with: make check
"""Structured logging with context propagation and dependency injection.

Family module for ``FlextUtilitiesLogging``: the composed class lives inside
its private family package so canonical facade files import it from a
private-family origin (ENFORCE-046); the root ``loggings.py`` namespace
module re-exports the single canonical binding.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import types
    from collections.abc import Mapping
    from contextlib import AbstractContextManager

    from flext_core import p, t
    from flext_core._utilities._logging import FlextUtilitiesLoggingSnapshot


class _FlextUtilitiesLoggingComposition:
    """Calls to ``FlextUtilitiesLoggingComposition``."""

    @staticmethod
    def apply_log_level(
        *,
        log_level: str | None = None,
        debug: bool | None = None,
        trace: bool | None = None,
    ) -> None:
        """Apply the effective level of settings values to every logger.

        The part documents the rest.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingComposition

        part = FlextUtilitiesLoggingComposition
        part.apply_log_level(log_level=log_level, debug=debug, trace=trace)

    @staticmethod
    def compose_native_logger(
        name: str,
        *,
        runtime_settings: p.LoggingSettings,
        options: p.StructlogOptions,
    ) -> p.NativeLoggingWrapper:
        """Compose a scoped logger without replacing the process configuration.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingComposition

        part = FlextUtilitiesLoggingComposition
        return part.compose_native_logger(
            name, runtime_settings=runtime_settings, options=options
        )

    @staticmethod
    def configure_structlog(
        *,
        settings: p.StructlogOptions | None = None,
        runtime_settings: p.LoggingSettings | None = None,
    ) -> None:
        """Initialize defaults once or apply explicitly supplied typed options.

        The part documents the rest.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingComposition

        part = FlextUtilitiesLoggingComposition
        part.configure_structlog(settings=settings, runtime_settings=runtime_settings)

    @staticmethod
    def ensure_structlog_configured() -> None:
        """Ensure structlog is configured (called automatically on first use)."""
        from flext_core._utilities._logging import FlextUtilitiesLoggingComposition

        part = FlextUtilitiesLoggingComposition
        part.ensure_structlog_configured()

    @staticmethod
    def structlog() -> types.ModuleType:
        """Return the imported structlog module for owner-internal access.

        The part documents the rest.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingComposition

        part = FlextUtilitiesLoggingComposition
        return part.structlog()


class _FlextUtilitiesLoggingContextBinding:
    """Calls to ``FlextUtilitiesLoggingContextBinding``."""

    @staticmethod
    def bind_context(scope: str, **context: t.JsonPayload) -> p.Result[bool]:
        """Bind native context and record this context's scoped key ownership.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingContextBinding

        part = FlextUtilitiesLoggingContextBinding
        return part.bind_context(scope, **context)

    @staticmethod
    def bind_global_context(**context: t.JsonPayload) -> p.Result[bool]:
        """Bind values in the current native logging context.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingContextBinding

        part = FlextUtilitiesLoggingContextBinding
        return part.bind_global_context(**context)

    @staticmethod
    def clear_global_context() -> p.Result[bool]:
        """Clear this context's native values and scoped key ownership.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingContextBinding

        part = FlextUtilitiesLoggingContextBinding
        return part.clear_global_context()

    @staticmethod
    def clear_scope(scope: str) -> p.Result[bool]:
        """Unbind the keys owned by this scope in the current context.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingContextBinding

        part = FlextUtilitiesLoggingContextBinding
        return part.clear_scope(scope)

    @staticmethod
    def logging_scope(
        scope: str, **context: t.JsonPayload
    ) -> AbstractContextManager[None]:
        """Restore previous correlation values and ownership even on failure.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingContextBinding

        part = FlextUtilitiesLoggingContextBinding
        return part.logging_scope(scope, **context)

    @staticmethod
    def to_container_context(
        context: Mapping[str, p.LogValue | t.JsonValue],
    ) -> t.JsonMapping:
        """Serialize owned fields once before entering the native processor chain.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingContextBinding

        part = FlextUtilitiesLoggingContextBinding
        return part.to_container_context(context)

    @staticmethod
    def to_container_value(
        value: p.LogValue | t.JsonValue,
    ) -> t.JsonValue:
        """Admit ordinary fields before canonical JSON normalization.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingContextBinding

        part = FlextUtilitiesLoggingContextBinding
        return part.to_container_value(value)

    @staticmethod
    def unbind_global_context(*keys: str) -> p.Result[bool]:
        """Unbind native keys and retire their scoped ownership.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingContextBinding

        part = FlextUtilitiesLoggingContextBinding
        return part.unbind_global_context(*keys)


class _FlextUtilitiesLoggingEntrypoints:
    """Calls to ``FlextUtilitiesLoggingEntrypoints``."""

    @staticmethod
    def create_module_logger(
        name: str,
        *,
        context: Mapping[str, t.JsonPayload | None] | None = None,
        runtime_settings: p.LoggingSettings | None = None,
        options: p.StructlogOptions | None = None,
    ) -> p.Logger:
        """Build a module binding, scoped when a root supplies policy or sinks.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingEntrypoints

        part = FlextUtilitiesLoggingEntrypoints
        return part.create_module_logger(
            name, context=context, runtime_settings=runtime_settings, options=options
        )

    @staticmethod
    def debug(
        message: str | p.FailureLike,
        *args: p.LogValue,
        **context: p.LogValue,
    ) -> p.LogResult:
        """Emit a DEBUG event without allocating a consumer-owned logger.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingEntrypoints

        part = FlextUtilitiesLoggingEntrypoints
        return part.debug(message, *args, **context)

    @staticmethod
    def error(
        message: str | p.FailureLike, *args: p.LogValue, **context: p.LogValue
    ) -> p.LogResult:
        """Emit ERROR for a failure recovered by the rules (Law 8).

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingEntrypoints

        part = FlextUtilitiesLoggingEntrypoints
        return part.error(message, *args, **context)

    @staticmethod
    def fatal(
        message: str | p.FailureLike, *args: p.LogValue, **context: p.LogValue
    ) -> p.LogResult:
        """Emit FATAL for the action that aborts the process (Law 8; == CRITICAL).

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingEntrypoints

        part = FlextUtilitiesLoggingEntrypoints
        return part.fatal(message, *args, **context)

    @staticmethod
    def fetch_logger(name: str) -> p.Logger:
        """Construct the canonical lazy logger for an explicit name.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingEntrypoints

        part = FlextUtilitiesLoggingEntrypoints
        return part.fetch_logger(name)

    @staticmethod
    def info(
        message: str | p.FailureLike, *args: p.LogValue, **context: p.LogValue
    ) -> p.LogResult:
        """Emit INFO for normal, informative calls (Law 8).

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingEntrypoints

        part = FlextUtilitiesLoggingEntrypoints
        return part.info(message, *args, **context)

    @staticmethod
    def log(
        message: str | p.FailureLike,
        *args: p.LogValue,
        level: str | None = None,
        **context: p.LogValue,
    ) -> p.LogResult:
        """Emit one event through the elected Core composition.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingEntrypoints

        part = FlextUtilitiesLoggingEntrypoints
        return part.log(message, *args, level=level, **context)

    @staticmethod
    def trace(
        message: str | p.FailureLike,
        *args: p.LogValue,
        **context: p.LogValue,
    ) -> p.LogResult:
        """Emit opt-in high-volume detail at DEBUG, never another severity.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingEntrypoints

        part = FlextUtilitiesLoggingEntrypoints
        return part.trace(message, *args, **context)

    @staticmethod
    def warning(
        message: str | p.FailureLike,
        *args: p.LogValue,
        **context: p.LogValue,
    ) -> p.LogResult:
        """Emit a WARNING event through the same pipeline.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingEntrypoints

        part = FlextUtilitiesLoggingEntrypoints
        return part.warning(message, *args, **context)


class _FlextUtilitiesLoggingExceptionInfo:
    """Calls to ``FlextUtilitiesLoggingExceptionInfo``."""

    @staticmethod
    def resolve_logging_exception_info(
        value: p.LoggingEventValue | tuple[p.AttributeProbe, ...] | None,
    ) -> t.LoggingExceptionInfo | None:
        """Resolve native exception inputs once, retaining a saved traceback.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingExceptionInfo

        part = FlextUtilitiesLoggingExceptionInfo
        return part.resolve_logging_exception_info(value)


class _FlextUtilitiesLoggingHandlers:
    """Calls to ``FlextUtilitiesLoggingHandlers``."""

    @staticmethod
    def create_logging_handler(
        *,
        stream: t.TextStream | None = None,
        console_renderer: bool = False,
        log_level: str | None = None,
        runtime_settings: p.LoggingSettings | None = None,
    ) -> p.LoggingHandler:
        """Compose native per-destination presentation with fail-loud delivery.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingHandlers

        part = FlextUtilitiesLoggingHandlers
        return part.create_logging_handler(
            stream=stream,
            console_renderer=console_renderer,
            log_level=log_level,
            runtime_settings=runtime_settings,
        )


class _FlextUtilitiesLoggingLevels:
    """Calls to ``FlextUtilitiesLoggingLevels``."""

    @staticmethod
    def drop_below_threshold(
        logger: p.OutputLogger | None,
        method_name: str,
        event_dict: p.LoggingEvent,
        *,
        threshold: int | None = None,
    ) -> p.LoggingEvent:
        """Apply the elected threshold before native enrichment and hooks.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingLevels

        part = FlextUtilitiesLoggingLevels
        return part.drop_below_threshold(
            logger, method_name, event_dict, threshold=threshold
        )

    @staticmethod
    def level_number(level: int | str) -> int:
        """Validate a standard severity and return its native number.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingLevels

        part = FlextUtilitiesLoggingLevels
        return part.level_number(level)

    @staticmethod
    def resolve_logging_settings(
        *,
        runtime_settings: p.LoggingSettings | None = None,
        log_level: str | None = None,
        debug: bool | None = None,
        trace: bool | None = None,
        logging_profile: str | None = None,
    ) -> p.LoggingSettings:
        """Validate optional overrides without I/O or process-wide mutation.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingLevels

        part = FlextUtilitiesLoggingLevels
        return part.resolve_logging_settings(
            runtime_settings=runtime_settings,
            log_level=log_level,
            debug=debug,
            trace=trace,
            logging_profile=logging_profile,
        )


class _FlextUtilitiesLoggingState:
    """Calls to ``FlextUtilitiesLoggingState``."""

    @staticmethod
    def configure_logging_state(
        settings: p.LoggingSettings,
        options: p.StructlogOptions,
        threshold: int,
    ) -> None:
        """Publish the state owned by the shared logging configuration."""
        from flext_core._utilities._logging import FlextUtilitiesLoggingState

        part = FlextUtilitiesLoggingState
        part.configure_logging_state(settings, options, threshold)

    @staticmethod
    def current() -> FlextUtilitiesLoggingSnapshot:
        """Return the one elected state owned by this part.

        The part documents the rest.

        """
        from flext_core._utilities._logging import FlextUtilitiesLoggingState

        part = FlextUtilitiesLoggingState
        return part.current()

    @staticmethod
    def logging_options() -> p.StructlogOptions:
        """Return the active composition for scoped lifecycle restoration."""
        from flext_core._utilities._logging import FlextUtilitiesLoggingState

        part = FlextUtilitiesLoggingState
        return part.logging_options()

    @staticmethod
    def logging_settings() -> p.LoggingSettings:
        """Return the elected application provider, or the actual Core settings."""
        from flext_core._utilities._logging import FlextUtilitiesLoggingState

        part = FlextUtilitiesLoggingState
        return part.logging_settings()


class FlextUtilitiesLogging(
    _FlextUtilitiesLoggingComposition,
    _FlextUtilitiesLoggingContextBinding,
    _FlextUtilitiesLoggingEntrypoints,
    _FlextUtilitiesLoggingExceptionInfo,
    _FlextUtilitiesLoggingHandlers,
    _FlextUtilitiesLoggingLevels,
    _FlextUtilitiesLoggingState,
):
    """Publish the logging family: context, composition and direct entrypoints."""


__all__: tuple[str, ...] = ("FlextUtilitiesLogging",)
