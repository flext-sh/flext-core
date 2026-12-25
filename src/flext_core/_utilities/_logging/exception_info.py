"""Logging exception resolution, metadata and formatting.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import re
import sys
import traceback
from types import TracebackType
from typing import TYPE_CHECKING

import flext_core

if TYPE_CHECKING:
    from collections.abc import Mapping

    from flext_core import p, t


class FlextUtilitiesLoggingExceptionInfo:
    """Own native exception resolution and its sanitized metadata."""

    @staticmethod
    def resolve_logging_exception_info(
        value: p.LoggingEventValue | tuple[p.AttributeProbe, ...] | None,
    ) -> t.LoggingExceptionInfo | None:
        """Resolve native exception inputs once, retaining a saved traceback.

        Returns:
            The exception triple or None when exception capture is disabled.

        Raises:
            TypeError: If the native exception input is invalid.

        """
        if value is True:
            value = sys.exception()
        if isinstance(value, BaseException):
            return type(value), value, value.__traceback__
        if value is None or value is False:
            return None
        if not isinstance(value, tuple) or len(value) != len(sys.exc_info()):
            msg = "exc_info must be an exception, saved tuple, boolean or None"
            raise TypeError(msg)
        if (
            isinstance(value[0], type)
            and issubclass(value[0], BaseException)
            and isinstance(value[1], BaseException)
            and (value[2] is None or isinstance(value[2], TracebackType))
        ):
            return value[0], value[1], value[2]
        msg = "exc_info must be an exception, saved tuple, boolean or None"
        raise TypeError(msg)

    @staticmethod
    def _exception_metadata(
        logger: p.OutputLogger,
        method_name: str,
        event: p.LoggingEvent,
    ) -> p.LoggingEvent:
        """Keep causal metadata before the native processor consumes exc_info.

        Returns:
            The event with its original exception metadata.

        """
        _ = logger, method_name
        info = FlextUtilitiesLoggingExceptionInfo.resolve_logging_exception_info(
            event.get("exc_info")
        )
        if info is not None:
            exception = info[1]
            event["_original_exception"] = exception
            event["exception_type"] = type(exception).__name__
            event["exception_message"] = flext_core.e.error_text(exception)
        return event

    @staticmethod
    def _rejected_inputs(error: BaseException, rendered: str) -> Mapping[str, str]:
        """Pair each validation error of a chain with its text without the input.

        The chain covers causes, contexts, groups and arguments. A native text is
        paired in every form it is printed: plain, behind each margin that
        ``rendered`` draws for an exception group, and escaped by ``repr``.

        Returns:
            The substitute of each native text, the outermost error first.

        """
        chain: dict[int, p.AttributeProbe] = {}
        pending: list[p.AttributeProbe | None] = [error]
        while pending:
            current = pending.pop()
            if current is None or id(current) in chain:
                continue
            chain[id(current)] = current
            if isinstance(current, BaseException):
                pending += (current.args, current.__cause__, current.__context__)
            if isinstance(current, BaseExceptionGroup):
                pending += current.exceptions
            elif isinstance(current, dict):
                pending += (*current, *current.values())
            elif isinstance(current, (list, tuple, set, frozenset)):
                pending += current
        margins = {"", *re.findall(r"^ +\| ", rendered, re.MULTILINE)}
        rewrites: dict[str, str] = {}
        for item in chain.values():
            if isinstance(item, flext_core.c.ValidationError):
                native = str(item)
                lines = native.splitlines(keepends=True)
                forms = (
                    *(margin.join(lines) for margin in margins),
                    repr(native)[1:-1],
                    repr(f'"{native}')[2:-1],
                )
                rewrites |= dict.fromkeys(forms, flext_core.e.error_text(item))
        return rewrites

    @staticmethod
    def _format_exception(exc_info: t.LoggingExceptionInfo) -> str:
        """Render native causes and notes without expanding traceback frames.

        Returns:
            Native exception text without the formatter's final newline.

        """
        formatted = traceback.format_exception(*exc_info, limit=0)
        return "".join(formatted).removesuffix("\n")


__all__: list[str] = ["FlextUtilitiesLoggingExceptionInfo"]
