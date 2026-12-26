"""Shared runtime predicates for u.matches_type.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

from flext_core._constants import FlextConstantsBase

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import ClassVar

    from flext_core import p, t


class FlextConstantsGuards:
    """Static type predicates shared by the protocol guards."""

    STRING_TYPE_PREDICATES: ClassVar[
        Mapping[str, Callable[[t.GuardInput[p.ProtocolGuardInput]], bool]]
    ] = MappingProxyType({
        "str": lambda v: isinstance(v, str),
        "dict": lambda v: isinstance(v, dict),
        "list": lambda v: isinstance(v, list),
        "tuple": lambda v: isinstance(v, tuple),
        "mapping": lambda v: isinstance(v, Mapping),
        "list_or_tuple": lambda v: isinstance(
            v, FlextConstantsBase.SEQUENCE_PAIR_TYPES
        ),
        **dict.fromkeys(
            ("sequence", "sequence_not_str", "sequence_not_str_bytes"),
            lambda v: isinstance(v, (list, tuple, range)),
        ),
        "sized": lambda v: hasattr(v, "__len__"),
        "callable": callable,
        "bytes": lambda v: isinstance(v, bytes),
        "int": lambda v: isinstance(v, int),
        "float": lambda v: isinstance(v, float),
        "bool": lambda v: isinstance(v, bool),
        "none": lambda v: v is None,
        "string_non_empty": lambda v: isinstance(v, str) and bool(v.strip()),
    })


__all__ = ["FlextConstantsGuards"]
