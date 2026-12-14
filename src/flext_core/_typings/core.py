"""FlextTypesCore - foundational, flat type aliases.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import ModuleType

from flext_core import _typings
from flext_core._typings import FlextTypesAnnotateds


class FlextTypesCore(FlextTypesAnnotateds):
    """Type aliases for core scalar/container foundations."""

    type TextOrBinaryContent = (
        _typings.FlextTypesPydantic.StrictStr | _typings.FlextTypesPydantic.StrictBytes
    )
    type RegistryBindingKey = str | type
    type RegistryModule = ModuleType

    type FileContent = (
        _typings.FlextTypesPydantic.StrictStr
        | _typings.FlextTypesPydantic.StrictBytes
        | Sequence[Sequence[str]]
    )
    type GeneralValueTypeMapping = Mapping[
        str,
        _typings.FlextTypingBase.Scalar,
    ]


__all__: list[str] = ["FlextTypesCore"]
