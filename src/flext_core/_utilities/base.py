"""Utilities base facade for flext-core.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core._models import FlextModelsPydantic


class FlextUtilitiesBase(FlextModelsPydantic):
    """Bootstrap-safe constructors inherited by the public utilities facade.

    ``type_adapter`` is inherited from the models Pydantic owner, so lower
    bootstrap owners consume it before ``u`` exists.
    """

    @staticmethod
    def create_instance[T](class_type: type[T]) -> T:
        """Allocate through the native constructor without invoking initialization.

        Returns:
            The instance allocated by Python for the requested class.

        """
        return object.__new__(class_type)


__all__: list[str] = ["FlextUtilitiesBase"]
