"""Structured logging with context propagation and dependency injection.

Family module for ``FlextUtilitiesLogging``: the composed class lives inside
its private family package so canonical facade files import it from a
private-family origin (ENFORCE-046); the root ``loggings.py`` namespace
module re-exports the single canonical binding.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from flext_core import c
from flext_core._utilities import (
    FlextUtilitiesLoggingConfig,
    FlextUtilitiesLoggingContext,
)
from flext_core._utilities._logging import (
    FlextUtilitiesLoggingBoundLogger,
    FlextUtilitiesLoggingNative,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from flext_core import p, t


class FlextUtilitiesLogging(
    FlextUtilitiesLoggingContext,
    FlextUtilitiesLoggingConfig,
):
    """Typed direct entrypoints over the native structlog composition.

    Composed via MRO from:
    - FlextUtilitiesLoggingContext — native context binding and SDK value boundaries
    - FlextUtilitiesLoggingConfig — single-responsibility logging parts
    """

    @classmethod
    def _direct_logger(cls) -> p.Logger:
        """Let native structlog resolve the real caller on each direct emission.

        Returns:
            The caller's canonical logger.

        """
        structlog = FlextUtilitiesLoggingNative.native_logging
        native = structlog.stdlib.LoggerFactory(
            ignore_frame_names=list(c.LOGGING_EMITTER_MODULES)
        )()
        return cls.create_module_logger(native.name)

    @staticmethod
    def _event_message(
        message: str | p.FailureLike, context: dict[str, p.LogValue]
    ) -> str:
        """Return the event message, moving a failure's causal data to context.

        Returns:
            The message to emit.

        """
        if isinstance(message, str):
            return message
        if message.error_code:
            context.setdefault("error_code", message.error_code)
        if message.error_data:
            context.setdefault("error_data", message.error_data)
        if message.exception is not None:
            context.setdefault("exc_info", message.exception)
        return message.error or ""

    @classmethod
    def log(
        cls,
        message: str | p.FailureLike,
        *args: p.LogValue,
        level: str | None = None,
        **context: p.LogValue,
    ) -> p.LogResult:
        """Emit one event through the elected Core composition.

        ``message`` is a message or a failed result. A failure contributes its
        message, ``error_code``, ``error_data`` and causal exception, as the
        result already normalized and redacted them.

        Returns:
            The native logging result.

        """
        message = cls._event_message(message, context)
        if context.get("exc_info") is None and sys.exc_info()[0] is not None:
            context["exc_info"] = True
        return cls._direct_logger().log(
            level if level is not None else c.LogLevel.INFO,
            message,
            *args,
            **context,
        )

    @classmethod
    def debug(
        cls,
        message: str | p.FailureLike,
        *args: p.LogValue,
        **context: p.LogValue,
    ) -> p.LogResult:
        """Emit a DEBUG event without allocating a consumer-owned logger.

        Returns:
            The native logging result.

        """
        return cls.log(message, *args, level=c.LogLevel.DEBUG, **context)

    @classmethod
    def trace(
        cls,
        message: str | p.FailureLike,
        *args: p.LogValue,
        **context: p.LogValue,
    ) -> p.LogResult:
        """Emit opt-in high-volume detail at DEBUG, never another severity.

        Returns:
            The native logging result.

        """
        message = cls._event_message(message, context)
        return cls._direct_logger().trace(message, *args, **context)

    @classmethod
    def warning(
        cls,
        message: str | p.FailureLike,
        *args: p.LogValue,
        **context: p.LogValue,
    ) -> p.LogResult:
        """Emit a WARNING event through the same pipeline.

        Returns:
            The native logging result.

        """
        return cls.log(message, *args, level=c.LogLevel.WARNING, **context)

    @classmethod
    def info(
        cls, message: str | p.FailureLike, *args: p.LogValue, **context: p.LogValue
    ) -> p.LogResult:
        """Emit INFO for normal, informative calls (Law 8).

        Returns:
            The native logging result.

        """
        return cls.log(message, *args, level=c.LogLevel.INFO, **context)

    @classmethod
    def error(
        cls, message: str | p.FailureLike, *args: p.LogValue, **context: p.LogValue
    ) -> p.LogResult:
        """Emit ERROR for a failure recovered by the rules (Law 8).

        Returns:
            The native logging result.

        """
        return cls.log(message, *args, level=c.LogLevel.ERROR, **context)

    @classmethod
    def fatal(
        cls, message: str | p.FailureLike, *args: p.LogValue, **context: p.LogValue
    ) -> p.LogResult:
        """Emit FATAL for the action that aborts the process (Law 8; == CRITICAL).

        Returns:
            The native logging result.

        """
        return cls.log(message, *args, level=c.LogLevel.CRITICAL, **context)

    @classmethod
    def fetch_logger(cls, name: str) -> p.Logger:
        """Construct the canonical lazy logger for an explicit name.

        Returns:
            The named canonical logger.

        """
        return cls.create_module_logger(name)

    @classmethod
    def create_module_logger(
        cls,
        name: str,
        *,
        context: Mapping[str, t.JsonPayload | None] | None = None,
        runtime_settings: p.LoggingSettings | None = None,
        options: p.StructlogOptions | None = None,
    ) -> p.Logger:
        """Build a module binding, scoped when a root supplies policy or sinks.

        Returns:
            The logger with its elected composition and supplied context.

        """
        # Foreign utility facades must construct the canonical logger, not `cls`.
        selected = runtime_settings
        if selected is None and options is not None:
            selected = cls.logging_settings()
        return FlextUtilitiesLoggingBoundLogger(
            name,
            owner=cls,
            context=context,
            runtime_settings=selected,
            native_logger=cls.compose_native_logger(
                name,
                runtime_settings=selected,
                options=options if options is not None else cls.logging_options(),
            )
            if selected is not None
            else None,
        )


__all__: tuple[str, ...] = ("FlextUtilitiesLogging",)
