"""Class bodies whose control flow cannot be decoded as linear bindings.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import flext_core
from flext_core import s
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flext_core import p


ENABLED = False


class ConditionalService(s[bool]):
    """Only one branch defines a runtime operation."""

    if ENABLED:

        def enabled(self) -> p.Result[bool]:
            """Run the enabled branch."""
            return flext_core.r[bool].ok(value=True)

    else:

        def disabled(self) -> p.Result[bool]:
            """Run the disabled branch."""
            return flext_core.r[bool].ok(value=False)


class ExceptionalService(s[bool]):
    """An exception table creates another path even without jump instructions."""

    try:

        def run(self) -> p.Result[bool]:
            """Run the declared operation."""
            return flext_core.r[bool].ok(value=True)

    finally:
        pass
