"""FlextConstantsLogging - log level + async + log message constants (SSOT).

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from enum import StrEnum, unique
from typing import TYPE_CHECKING

from flext_core._constants import FlextConstantsFile

if TYPE_CHECKING:
    from typing import ClassVar


class FlextConstantsLogging:
    """SSOT for logging level enumeration and log message templates."""

    @unique
    class LogLevel(StrEnum):
        """Standard log levels."""

        DEBUG = "DEBUG"
        INFO = "INFO"
        WARNING = "WARNING"
        ERROR = "ERROR"
        CRITICAL = "CRITICAL"

    @unique
    class LoggingOperation(StrEnum):
        """Canonical operation identifiers used in logging context failure reports."""

        BIND_CONTEXT = "bind context for scope"
        BIND_GLOBAL = "bind global context"
        CLEAR_GLOBAL = "clear global context"
        CLEAR_SCOPE = "clear scope"
        UNBIND_GLOBAL = "unbind global context"
        GET_CALLER_SOURCE = "get_caller_source_path"
        SHOULD_INCLUDE_STACK = "should_include_stack_trace"

    @unique
    class LoggingProfile(StrEnum):
        """Diagnostic output presentation profiles."""

        CONSOLE = "console"
        JSON = "json"

    ASYNC_ENABLED: ClassVar[bool] = True
    ASYNC_BLOCK_ON_FULL: ClassVar[bool] = False

    MAX_FILE_SIZE: ClassVar[int] = 10485760
    BACKUP_COUNT: ClassVar[int] = 5

    # Workspace / path detection
    REPOSITORY_ROOT_MARKERS: ClassVar[frozenset[str]] = frozenset({
        FlextConstantsFile.PYPROJECT_FILENAME,
        FlextConstantsFile.GIT_DIR_NAME,
        FlextConstantsFile.POETRY_LOCK_FILENAME,
    })
    VENV_DIR_NAME: ClassVar[str] = ".venv"
    MODULE_FRAME_NAME: ClassVar[str] = "<module>"
    FRAME_SELF_KEY: ClassVar[str] = "self"

    # Logger identity
    LOGGER_NAME_FLEXT_CORE: ClassVar[str] = "flext_core"

    # Module prefixes that emit for a caller; callsite resolution skips them
    LOGGING_EMITTER_MODULES: ClassVar[tuple[str, ...]] = (
        "flext_core._utilities._logging",
        "flext_core._utilities.logging",
        "flext_core._result",
    )

    # Exceptions caught by context binding / unbinding helpers
    CONTEXT_EXCEPTIONS: ClassVar[tuple[type[Exception], ...]] = (
        AttributeError,
        TypeError,
        ValueError,
        RuntimeError,
        KeyError,
    )

    _TEMPLATE_REGISTERED: ClassVar[str] = "Registered {subject}"
    LOG_REGISTERED_AUTO_DISCOVERY_HANDLER: ClassVar[str] = _TEMPLATE_REGISTERED.format(
        subject="auto-discovery handler",
    )
    LOG_REGISTERED_EVENT_SUBSCRIBER: ClassVar[str] = _TEMPLATE_REGISTERED.format(
        subject="event subscriber",
    )
    LOG_REGISTERED_HANDLER: ClassVar[str] = _TEMPLATE_REGISTERED.format(
        subject="handler",
    )
    LOG_SERVICE_REGISTRATION_FAILED: ClassVar[str] = "Service registration failed"
    LOG_INTERNAL_OPERATION_FAILED: ClassVar[str] = "Internal logger operation failed"
    LOG_CONTEXT_REMOVAL_FAILED: ClassVar[str] = (
        "Failed to validate context after removal"
    )


__all__: tuple[str, ...] = ("FlextConstantsLogging",)
