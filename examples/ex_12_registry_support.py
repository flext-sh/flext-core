"""Original decorated callables of the registry example.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import examples
from examples import h, m, p, t


@h.handler(command=m.Examples.CommandA, options=m.DecoratorConfig(priority=3))
def discovered_handler(message: p.Routable) -> t.JsonPayload:
    """Return the original owned payload without serializing it.

    Raises:
        TypeError: If the message is not CommandA.

    """
    if not isinstance(message, m.Examples.CommandA):
        msg = "Expected CommandA"
        raise TypeError(msg)
    return message


@h.handler(command=m.Examples.CommandB)
def amount_handler(message: p.Routable) -> p.Result[t.JsonPayload]:
    """Execute a second route through the canonical Result boundary.

    Returns:
        The command amount or an invalid-message failure.

    """
    if not isinstance(message, m.Examples.CommandB):
        return examples.r[t.JsonPayload].fail("Expected CommandB")
    return examples.r[t.JsonPayload].ok(message.amount)
