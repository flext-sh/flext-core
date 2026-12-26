"""Guards type protocol string module.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from flext_core._constants import FlextConstantsBase, FlextConstantsGuards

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
                and not isinstance(value, FlextConstantsBase.STR_BINARY_TYPES)
                and bool(value)
            )
        predicate = FlextConstantsGuards.STRING_TYPE_PREDICATES.get(type_name)
        return predicate is not None and predicate(value)


__all__ = ["FlextUtilitiesGuardsTypeProtocolString"]
