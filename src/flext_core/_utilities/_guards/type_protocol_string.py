"""Guards type protocol string module.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from flext_core import c

if TYPE_CHECKING:
    from flext_core import p


class FlextUtilitiesGuardsTypeProtocolString:
    """Evaluate the named predicates used by protocol guards."""

    @staticmethod
    def _run_string_type_check(type_name: str, value: p.ProtocolGuardInput) -> bool:
        """Match a named type or a non-empty collection.

        Returns:
            Whether the value matches, or False for an unknown name.

        """
        if type_name == "dict_non_empty":
            return isinstance(value, Mapping) and bool(value)
        if type_name == "list_non_empty":
            return (
                isinstance(value, Sequence)
                and not isinstance(value, c.STR_BINARY_TYPES)
                and bool(value)
            )
        if type_name in c.SEQUENCE_SELECTORS:
            return isinstance(value, c.GUARD_SEQUENCE_TYPES)
        match type_name:
            case "list_or_tuple":
                matched = isinstance(value, c.SEQUENCE_PAIR_TYPES)
            case "mapping":
                matched = isinstance(value, Mapping)
            case "sized":
                matched = hasattr(value, "__len__")
            case "callable":
                matched = callable(value)
            case "none":
                matched = value is None
            case "string_non_empty":
                matched = isinstance(value, str) and bool(value.strip())
            case _:
                matched = any(
                    kind.__name__ == type_name and isinstance(value, kind)
                    for kind in c.GUARD_BUILTIN_TYPES
                )
        return matched


__all__ = ["FlextUtilitiesGuardsTypeProtocolString"]
