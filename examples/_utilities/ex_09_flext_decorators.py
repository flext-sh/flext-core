"""Utilities for relocated helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from functools import wraps
from typing import TYPE_CHECKING

from flext_core import p, r, u

if TYPE_CHECKING:
    from collections.abc import Callable


class ExamplesFlextUtilitiesEx09FlextDecorators:
    """Utilities for relocated helpers."""

    @staticmethod
    def log_result[**P, T](fn: Callable[P, T]) -> Callable[P, T]:
        """Log each call, then pass the result through.

        Returns:
        The resulting ``Callable[P, T]``.

        """

        @wraps(fn)
        def _wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            _ = u.fetch_logger(fn.__name__).info(f"calling {fn.__name__}")
            return fn(*args, **kwargs)

        return _wrapper

    @staticmethod
    @log_result
    def run() -> p.Result[str]:
        """Return a deterministic decorators-like response.

        Returns:
        A deterministic decorators-like response.

        """
        return r[str].ok("decorator-example")

    @staticmethod
    def main() -> None:
        """Run the example as a script; names stay local so the package exports none.

        Raises:
        RuntimeError: If decorator example failed.

        """
        result = ExamplesFlextUtilitiesEx09FlextDecorators.run()
        if not result.success:
            msg = "decorator example failed"
            raise RuntimeError(msg)


__all__: list[str] = ["ExamplesFlextUtilitiesEx09FlextDecorators"]
