"""Immutable discriminators for u.matches_type.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_core._constants import FlextConstantsBase

if TYPE_CHECKING:
    from typing import ClassVar


class FlextConstantsGuards:
    """Native type groups and selectors for u.matches_type."""

    GUARD_BUILTIN_TYPES: ClassVar = (
        *FlextConstantsBase.PRIMITIVES_TYPES,
        bytes,
        dict,
        list,
        tuple,
    )
    GUARD_SEQUENCE_TYPES: ClassVar = (*FlextConstantsBase.SEQUENCE_PAIR_TYPES, range)
    SEQUENCE_SELECTORS: ClassVar = frozenset({
        "sequence",
        "sequence_not_str",
        "sequence_not_str_bytes",
    })
    NON_EMPTY_SELECTORS: ClassVar = frozenset({
        "string_non_empty",
        "dict_non_empty",
        "list_non_empty",
    })


__all__ = ["FlextConstantsGuards"]
